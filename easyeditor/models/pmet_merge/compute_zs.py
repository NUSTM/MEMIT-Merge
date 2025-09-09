from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..rome import repr_tools
from ...util import nethook

from .pmet_hparams import PMET_MergeHyperParams


def compute_zs(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: PMET_MergeHyperParams,
    layer: int,
    context_templates: List[str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the value (right) vector for the rank-1 update in PMET-Merge.
    
    This function implements the core computation for finding the optimal value vector
    that minimizes the editing objective in the PMET-Merge algorithm. It processes
    multiple requests and computes weighted gradients to find the best update direction.
    
    Args:
        model: The language model to edit
        tok: Tokenizer for the model
        requests: List of editing requests containing prompts and target outputs
        hparams: Hyperparameters for the PMET-Merge algorithm
        layer: Layer index where the edit will be applied
        context_templates: Templates for generating context variations
    
    Returns:
        Tuple of (key_matrix, value_matrix) for the rank-1 update
    """
    BATCH_SIZE = hparams.gradient_batchsize

    # Get model parameters
    if "neo" in model.config._name_or_path or "gpt2" in model.config._name_or_path or "qwen" in model.config._name_or_path.lower():
        ln_f = nethook.get_module(model, hparams.ln_f_module)
        lm_head_module = nethook.get_module(model, hparams.lm_head_module)
        lm_w = nethook.get_parameter(lm_head_module, "weight").T
    else:
        lm_w, ln_f = (
            nethook.get_parameter(model, f"{hparams.lm_head_module}.weight").T,
            nethook.get_module(model, hparams.ln_f_module),
        )
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError as _:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

    print("Computing right vector (v)")

    # Tokenize target into list of int token IDs
    target_idss = []
    for request in requests:
        target_ids = tok.encode(request["target_new"], return_tensors="pt", add_special_tokens=False)[0]

        if target_ids[0] == tok.bos_token_id or target_ids[0] == tok.unk_token_id:
            target_ids = target_ids[1:]
        target_idss.append(target_ids)

    rewriting_prompts, kl_prompts = [], []
    request_indicator_ls = []
    request_indicator_idxls = [0]
    for idx, (request, target_ids) in enumerate(zip(requests, target_idss)):
        req_prompt = request["prompt"]
        prefixed_prompts = [
            context.format(req_prompt) + tok.decode(target_ids[:-1])
            for context_types in context_templates
            for context in context_types
        ]
        request_indicator_ls += [idx]*len(prefixed_prompts)  # to indicate which request the prompt belongs to
        request_indicator_idxls.append(request_indicator_idxls[-1] + len(prefixed_prompts))
        rewriting_prompts += prefixed_prompts
    kl_prompts = ["{} is a"]  # KL prompts should be sufficient with one
    
    KL_LOCA_DEBUG = False
    if not KL_LOCA_DEBUG:
        kl_prompts = ["{} is a"]  # KL prompts should be sufficient with one
    else:
        kl_prompts = ["{} is a"]*len(requests)  # KL prompts should be sufficient with one
    all_prompts = rewriting_prompts + kl_prompts
    # Each knowledge edit has 6 rewriting_prompts, and there is one KL prompt in the large batch
    # Large batch refers to edit_size, which is the number of same-subject edits in the batch, unrelated to BATCH_SIZE=10
    # For example, editing 20 items simultaneously, even with BATCH_SIZE=10, all_prompts would be 121 items


    # Finalize rewrite and loss layers
    loss_layer = max(hparams.v_loss_layer, layer)
    print(f"Rewrite layer is {layer}")
    print(f"Tying optimization objective to {loss_layer}")

    # Set up an optimization over a latent vector that, when output at the
    # rewrite layer, i.e. hypothesized fact lookup location, will induce the
    # target token to be predicted at the final layer.
    input_tok = tok(
        [prompt.format(request["subject"]) for prompt in all_prompts],
        return_tensors="pt",
        padding=True,
    )

    # Compute rewriting targets
    rewriting_targets = torch.tensor(-100, device=f"cuda").repeat(
        len(rewriting_prompts), *input_tok["input_ids"].shape[1:]
    )
    # Change target ids here, use different target ids for different requests
    for i in range(len(rewriting_prompts)):
        target_ids = target_idss[request_indicator_ls[i]]
        ex_len = input_tok["attention_mask"][i].sum()
        rewriting_targets[i, ex_len - len(target_ids) : ex_len] = target_ids

    # Compute indices of the tokens where the fact is looked up
    lookup_idxs = [
        find_fact_lookup_idx(
            prompt, request["subject"], tok, hparams.fact_token, verbose=(i == 0)
        )
        for i, prompt in enumerate(all_prompts)
    ]

    # Finalize rewrite and loss layers
    loss_layer = max(hparams.v_loss_layer, layer)
    print(f"Rewrite layer is {layer}")
    print(f"Tying optimization objective to {loss_layer}")

    # Set up an optimization over a latent vector that, when output at the
    # rewrite layer, i.e. hypothesized fact lookup location, will induce the
    # target token to be predicted at the final layer.
    if hasattr(model.config, 'hidden_size'):
        delta_attn = torch.zeros((model.config.hidden_size,), requires_grad=True, device="cuda")
        delta_mlp = torch.zeros((model.config.hidden_size,), requires_grad=True, device="cuda")
    elif hasattr(model.config, 'n_embd'):
        delta_attn = torch.zeros((model.config.n_embd,), requires_grad=True, device="cuda")
        delta_mlp = torch.zeros((model.config.n_embd,), requires_grad=True, device="cuda")
    else:
        raise NotImplementedError
        
    target_init_attn, target_init_mlp, kl_distr_init = None, None, None

    batch_idx = 0
    attn_batch_idx = 0
    # Inserts new "delta" variable at the appropriate part of the computation
    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init_attn, target_init_mlp, batch_idx, attn_batch_idx

        if cur_layer == hparams.mlp_module_tmp.format(layer):
            # Store initial value of the vector of interest
            if target_init_mlp is None:
                print("Recording initial value of v* in mlp")
                # Initial value is recorded for the clean sentence
                if isinstance(cur_out, tuple):
                    target_init_mlp = cur_out[0][0, lookup_idxs[0]].detach().clone()
                else:
                    target_init_mlp = cur_out[0, lookup_idxs[0]].detach().clone()

            cur_lookup_idxs = lookup_idxs[batch_idx*BATCH_SIZE:(batch_idx+1)*BATCH_SIZE]
            batch_idx += 1

            # Add intervened delta
            for i, idx in enumerate(cur_lookup_idxs):
                if isinstance(cur_out, tuple):
                    cur_out[0][i, idx, :] += delta_mlp
                else:
                    cur_out[i, idx, :] += delta_mlp

        if cur_layer == hparams.attn_module_tmp.format(layer):
            # Store initial value of the vector of interest
            if target_init_attn is None:
                print("Recording initial value of v* in attn")
                # Initial value is recorded for the clean sentence
                if isinstance(cur_out, tuple):
                    target_init_attn = cur_out[0][0, lookup_idxs[0]].detach().clone()
                else:
                    target_init_attn = cur_out[0, lookup_idxs[0]].detach().clone()
                    
            cur_lookup_idxs = lookup_idxs[attn_batch_idx*BATCH_SIZE:(attn_batch_idx+1)*BATCH_SIZE]
            attn_batch_idx += 1
            # Add intervened delta
            for i, idx in enumerate(cur_lookup_idxs):
                if isinstance(cur_out, tuple):
                    cur_out[0][i, idx, :] += delta_attn
                else:
                    cur_out[i, idx, :] += delta_attn
        return cur_out

    # Optimizer
    opt = torch.optim.Adam([delta_mlp, delta_attn], lr=hparams.v_lr)
    nethook.set_requires_grad(False, model)
    init_edit = True
    nll_loss_factor = hparams.nll_loss_factor
    kl_factor = hparams.kl_factor
    # Execute optimization
    for it in range(hparams.v_num_grad_steps):
        opt.zero_grad()

        kl_loss = torch.tensor(0)
        loss_sum = 0
        batch_idx = 0
        attn_batch_idx = 0
        pre_kl_ind = 0
        for ind in range(0, len(lookup_idxs), BATCH_SIZE):
            inp_tok = {'input_ids' :input_tok['input_ids'][ind:ind+BATCH_SIZE].to("cuda"), 
             'attention_mask': input_tok['attention_mask'][ind:ind+BATCH_SIZE].to("cuda")}

            # Forward propagation
            with nethook.TraceDict(
                module=model,
                layers=[
                    hparams.layer_module_tmp.format(loss_layer),
                    hparams.mlp_module_tmp.format(layer),
                    hparams.attn_module_tmp.format(layer),
                ],
                retain_input=False,
                retain_output=True,
                edit_output=edit_output_fn,
            ) as tr:
                logits = model(**inp_tok).logits
            output = tr[hparams.layer_module_tmp.format(loss_layer)].output[0]
            part_rewriting_targets = rewriting_targets[ind:ind+BATCH_SIZE]
            if output.shape[1] != part_rewriting_targets.shape[1]:
                # This should be due to the difference between GPT and llama structures? Maybe not
                output=torch.transpose(output, 0, 1)

            if ind+BATCH_SIZE > len(lookup_idxs)-len(kl_prompts):
                if len(lookup_idxs)-len(kl_prompts) > ind:
                    kl_logits = torch.stack(
                        [
                            logits[len(lookup_idxs)-len(kl_prompts)-ind+i, idx, :]
                            for i, idx in enumerate(lookup_idxs[-len(kl_prompts) :ind+BATCH_SIZE])
                        ],
                        dim=0,
                    )
                    full_repr = output[:len(lookup_idxs)-len(kl_prompts)-ind]
                else:
                    # Pure kl_prompt calculation
                    kl_logits = torch.stack(
                        [
                            logits[i, idx, :]
                            for i, idx in enumerate(lookup_idxs[ind:ind+BATCH_SIZE])
                        ],
                        dim=0,
                    )
                    full_repr = output
                # Compute distribution for KL divergence

                kl_log_probs = torch.nn.functional.log_softmax(kl_logits, dim=1)
                if init_edit:
                    if kl_distr_init is None:
                        kl_distr_init = kl_log_probs.detach().clone()
                    else:
                        kl_distr_init = torch.cat([kl_distr_init,kl_log_probs.detach().clone()])
                kl_loss = hparams.kl_factor * torch.nn.functional.kl_div(
                    kl_distr_init[pre_kl_ind:pre_kl_ind+len(kl_log_probs)], kl_log_probs, log_target=True, reduction="batchmean"
                )
                pre_kl_ind = pre_kl_ind+len(kl_log_probs)
            else:
                full_repr = output    

            log_probs = torch.log_softmax(ln_f(full_repr) @ lm_w + lm_b, dim=2)
            loss = torch.gather(
                log_probs,
                2,
                torch.where(part_rewriting_targets != -100, part_rewriting_targets, 0).unsqueeze(2).to(log_probs.device),
            ).squeeze(2)
            mask = (part_rewriting_targets != -100).float()
            max_probs = torch.max(log_probs, dim = 2)[0]
            max_prob = torch.exp((max_probs * mask).sum(1) / target_ids.size(0)).mean().item()
            # Aggregate total losses
            target_idsize_ls = [target_idss[request_indicator_ls[i]].size(0) for i in range(ind, min(ind+BATCH_SIZE, len(request_indicator_ls)))]
            nll_loss_each = torch.div(-(loss * mask.to(loss.device)).sum(1), torch.tensor(target_idsize_ls, device=loss.device))

            nll_loss = nll_loss_each.mean()
            weight_decay = hparams.v_weight_decay * (
                torch.norm(delta_mlp) / torch.norm(target_init_mlp) ** 2 + torch.norm(delta_attn) / torch.norm(target_init_attn) ** 2
            )

            floss = torch.tensor(0.).to("cuda")
            if not torch.isnan(weight_decay):
                floss += weight_decay.to(floss.device)

            if not torch.isnan(kl_loss) and kl_loss:
                floss += kl_loss.to(floss.device)
            if not torch.isnan(nll_loss):
                floss += nll_loss.to(floss.device)

            prob = torch.exp(-nll_loss_each).mean().item()
            print(
                f"loss {np.round(floss.item(), 3)} = {np.round(nll_loss.item(), 3)} + {np.round(kl_loss.item(), 3)} + {np.round(weight_decay.item(), 3)} "
                f"avg prob of [{request['target_new']}] "  # this is no longer true in PMET-Merge setting
                f"{prob}"
            )
            floss.backward()
            loss_sum += floss.item()


        if loss_sum < 5e-2:
            break
        opt.step()
        
            
        if it == hparams.v_num_grad_steps - 1:
            break


        # Project within L2 ball
        max_norm = hparams.clamp_norm_factor * target_init_mlp.norm()
        if delta_mlp.norm() > max_norm:
            with torch.no_grad():
                delta_mlp[...] = delta_mlp * max_norm / delta_mlp.norm()

        max_norm = hparams.clamp_norm_factor * target_init_attn.norm()
        if delta_attn.norm() > max_norm:
            with torch.no_grad():
                delta_attn[...] = delta_attn * max_norm / delta_attn.norm()

    target_attn = target_init_attn + delta_attn
    target_mlp = target_init_mlp + delta_mlp
    print(
        f"[ATTN]: Init norm {target_init_attn.norm()} | Delta norm {delta_attn.norm()} | Target norm {target_attn.norm()}",
        f"[MLP]: Init norm {target_init_mlp.norm()} | Delta norm {delta_mlp.norm()} | Target norm {target_mlp.norm()}",
    )

    return target_attn, target_mlp


def get_module_input_output_at_words(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    context_templates: List[str],
    words: List[str],
    module_template: str,
    fact_token_strategy: str,
) -> Tuple[torch.Tensor]:
    """
    Retrieves detached representations for a word at the input and
    output of a particular layer module.
    """

    word_repr_args = dict(
        model=model,
        tok=tok,
        layer=layer,
        module_template=module_template,
    )
    if "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0:
        context_info = dict(
            context_templates=context_templates,
            words=words,
        )
        subtoken = fact_token_strategy[len("subject_") :]
        l_input, l_output = repr_tools.get_reprs_at_word_tokens(
            track="both", subtoken=subtoken, **context_info, **word_repr_args
        )
    elif fact_token_strategy == "last":
        raise Exception("This is definitely bugged, fix it.")
        context_info = dict(
            contexts=[
                tmp[i].format(words[i]) for i, tmp in enumerate(context_templates)
            ],
            idxs=[000000],
        )
        l_input, l_output = repr_tools.get_reprs_at_idxs(
            track="both", **context_info, **word_repr_args
        )
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    return l_input.detach(), l_output.detach()

def get_modules_input_output_at_words(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    context_templates: List[str],
    words: List[str],
    module_templates: List[str],
    fact_token_strategy: str,
) -> Tuple[torch.Tensor]:
    """
    Retrieves detached representations for a word at the input and
    output of a particular layer module.
    """

    word_repr_args = dict(
        model=model,
        tok=tok,
        layer=layer,
        module_template=module_templates,
    )
    if "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0:
        context_info = dict(
            context_templates=context_templates,
            words=words,
        )
        subtoken = fact_token_strategy[len("subject_") :]
        l_input1, l_input2 = repr_tools.get_inputs_at_word_tokens(
            track="in", subtoken=subtoken, **context_info, **word_repr_args
        )
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    return l_input1.detach(), l_input2.detach()

def find_fact_lookup_idx(
    prompt: str,
    subject: str,
    tok: AutoTokenizer,
    fact_token_strategy: str,
    verbose=True,
) -> int:
    """
    Computes hypothesized fact lookup index given a sentence and subject.
    """

    ret = None
    if fact_token_strategy == "last":
        ret = -1
    elif (
        "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0
    ):
        ret = repr_tools.get_words_idxs_in_templates(
            tok=tok,
            context_templates=[prompt],
            words=[subject],
            subtoken=fact_token_strategy[len("subject_") :],
        )[0][0]
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    sentence = prompt.format(subject)
    if verbose:
        print(
            f"Lookup index found: {ret} | Sentence: {sentence} | Token:",
            tok.decode(tok(sentence)["input_ids"][ret]),
        )

    return ret