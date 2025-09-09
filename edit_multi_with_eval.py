import os
import os.path
import sys
import json
import random
sys.path.append('.')
sys.path.append('..')
from easyeditor import (
    FTHyperParams, 
    MEMITHyperParams, 
    MEMIT_MergeHyperParams,
    PMETHyperParams,
    PMET_MergeHyperParams,
    AlphaEditHyperParams
    )
from easyeditor import BaseEditor, BatchEditor, seed_everything
from easyeditor import KnowEditDataset
from easyeditor.evaluate import exact_evaluate

import torch
import argparse
import pandas as pd
from time import time



def main():
    """
    Main function for editing and evaluating model edits.
    
    Edits one data point at a time, then immediately evaluates the effect of this edit.
    Continues editing the model in this way until all data points are processed.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--editing_method', required=True, type=str)
    parser.add_argument('--hparams_dir', required=True, type=str)
    parser.add_argument('--data_dir', default='data/same_subject_same_format_final.json', type=str)
    parser.add_argument('--ds_size', default=None, type=int)
    parser.add_argument('--rollback', action=argparse.BooleanOptionalAction)
    parser.add_argument('--rollback_freq', default=1, type=int)
    parser.add_argument('--edit_size', default=1, type=int)
    parser.add_argument('--datatype', default="knowedit",type=str)
    parser.add_argument('--model_save_dir', default='./output/', type=str)
    parser.add_argument('--metrics_save_dir', default='./results/evaluations/', type=str)
    parser.add_argument('--bandwidth', default=5, type=float)
    parser.add_argument('--save_edited_model', action=argparse.BooleanOptionalAction)
    parser.add_argument('--null_proj_threshold', default="", type=str)
    parser.add_argument('--kl_factor', default=None, type=float)
    parser.add_argument('--pre_continue', action=argparse.BooleanOptionalAction)
    parser.add_argument('--aug_batch_edit', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--kmemit_groupsize', default=-1, type=int)
    parser.add_argument('--res_simplified', action=argparse.BooleanOptionalAction)
    parser.add_argument('--seed', default=None, type=int)
    
    args = parser.parse_args()
    if args.seed is not None:
        # The editor package automatically seeds with 42. If you need to change the seed, input an argument and change it here
        seed_everything(args.seed)
    
    if args.editing_method == 'FT':
        editing_hparams = FTHyperParams
    elif args.editing_method == 'MEMIT':
        editing_hparams = MEMITHyperParams
    elif args.editing_method == 'MEMIT-Merge':
        editing_hparams = MEMIT_MergeHyperParams
    elif args.editing_method == 'PMET':
        editing_hparams = PMETHyperParams
    elif args.editing_method == 'PMET-Merge':
        editing_hparams = PMET_MergeHyperParams
    elif args.editing_method == 'AlphaEdit':
        editing_hparams = AlphaEditHyperParams
    else:
        print(args.editing_method)
        raise NotImplementedError
    DATA_PATH = args.data_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert(torch.cuda.is_available())
    

    datas = KnowEditDataset(DATA_PATH,size=args.ds_size)
    all_evaluation_metrics =  ["portability_r", "portability_s", "portability_l", "locality_rs", "locality_f"]
    
    
    

    RES_SIMPLIFIED = args.res_simplified

    hparams = editing_hparams.from_hparams(args.hparams_dir)
    model_path = hparams.model_name
    model_name = model_path.split("/")[-1]
    
    if args.kl_factor is not None:
        hparams.kl_factor = args.kl_factor
    editor = BaseEditor.from_hparams(hparams)
    kwargs = {}
    kwargs["bandwidth"] = args.bandwidth
    if args.kmemit_groupsize == 1:
        kwargs["noreuse_key"] = kwargs["only_one"] = True
    
    # Consider the difference between editing one and editing multiple items
    if args.rollback:
        save_sub_dir = "rollback/"
    else:
        save_sub_dir = "sequential/"
    output_path = args.metrics_save_dir + save_sub_dir + model_name + "/" + args.editing_method 
    if args.editing_method == "Z-ROME" or args.editing_method == "R-ROME":
        if editing_hparams.original_implementation:
            output_path = args.metrics_save_dir + save_sub_dir + model_name + "/" + args.editing_method + "_ori" 
            
    if not args.aug_batch_edit:
        output_path += "_seqedit"
            
    if args.edit_size > 1:
        output_path += "_batcheditsize_" + str(args.edit_size) + "_"

    if args.editing_method == 'K-MEMIT':
        output_path += "_bandwidth_" + str(args.bandwidth) + "_"
        output_path += "_USE_THRESHOLD_"
        if "noreuse_key" in kwargs:
            output_path += "_noreuse_key_"
        if "only_one" in kwargs:
            output_path += "_only_one_"
        
    if args.editing_method == "N-MEMIT" and args.null_proj_threshold:
        kwargs["null_proj_threshold"] = args.null_proj_threshold
        output_path += f"_null_proj_threshold{args.null_proj_threshold}_"
    hparams_name = args.hparams_dir.split("/")[-1]
    output_path += f"_hp_{hparams_name}_"
    
    if args.kl_factor is not None:
        output_path += f"_kl_{args.kl_factor}_"
        
    if args.seed is not None:
        output_path += f"_seed_{args.seed}_"
        
    
    output_path += "_rollbackat_" + str(args.rollback_freq) + "_" + DATA_PATH.split("/")[-1].split(".")[0]

    all_results = []
    fd = None
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fd = open(output_path, "w", encoding='utf-8')

    if not RES_SIMPLIFIED:
        pre_res_path = args.metrics_save_dir  + model_name + "_" + DATA_PATH.split("/")[-1].split(".")[0] + "_prefile.json"
    else:
        pre_res_path = args.metrics_save_dir  + model_name + "_" + DATA_PATH.split("/")[-1].split(".")[0] + "_prefile_simplified.json"
        
    
    pre_results = []
    if os.path.exists(pre_res_path):
        try:
            with open(pre_res_path, "r") as pre_f:
                pre_results = json.load(pre_f)
        except Exception as e:
            print(e)
    if len(datas) != len(pre_results):
        if args.pre_continue:
            pre_results += exact_evaluate.generate_pre_results(datas[len(pre_results):], editor.tok, editor.model, model_name, all_evaluation_metrics, device, fd=None, pre_res_path=pre_res_path)
        else:
            pre_results = exact_evaluate.generate_pre_results(datas, editor.tok, editor.model, model_name, all_evaluation_metrics, device, fd=None, pre_res_path=pre_res_path)
        with open(pre_res_path, "w") as pre_f:
            json.dump(pre_results, pre_f)
        assert len(datas) == len(pre_results)

     
    all_results = []
    all_roll_weights = []
    i = 0
    while i < len(datas):
        # Edit i-th to (i+args.edit_size)-th data
        data_subset = datas[i:i+args.edit_size]
        prompts = [p['prompt'] for p in data_subset]
        target_news = [p['target_new'] for p in data_subset]
        subjects = [p['subject'] for p in data_subset]
        if not args.aug_batch_edit:
            # Edit one by one or together in a batch
            for data in data_subset:
                _, edited_model, weights_copy = editor.single_edit(
                    prompt=data['prompt'],
                    target_new=data['target_new'],
                    subject=data['subject'],
                    keep_original_weight=args.rollback,
                    **kwargs
                )
                if edited_model is None:
                    i += args.edit_size
                    continue
                all_roll_weights.append(weights_copy)
        else:
            _, edited_model, weights_copy = editor.multi_edit(
                data_subset = data_subset, 
                keep_original_weight=args.rollback,
                **kwargs
            )
            if edited_model is None:
                i += args.edit_size
                continue
            all_roll_weights.append(weights_copy)
            
        for inner_idx, (prompt, subject, target_new) in enumerate(zip(prompts, subjects, target_news)):
            # Evaluate this edit 
            result_dict = {}
            if fd is not None:
                print(file=fd)
                print(file=fd)
                print("-"*30 + "New Edit Eval" + "-"*30,file=fd)
            if args.editing_method == 'Z-ROME':
                edited_model.model_name = model_name
                edited_model.pre_forward(prompt, subject)
                
            # Need to completely simplify evaluate to not require the previous model. Only calculate match
            res = exact_evaluate.evaluate_a_sample_post(model_name,editor.tok, edited_model, 
                                                        prompt=prompt, target_new=target_new, pre_res = pre_results[i+inner_idx]['efficiency'][0],device=device, fd=fd)
            if args.editing_method == 'Z-ROME':
                edited_model.clean_hooks()
            result_dict["prompt"] = res["prompt"]
            result_dict["target_new"] = res["target_new"]
            result_dict["edit_match"] = res["exact_matching"] == "Edited" or res["exact_matching"] == "Both"
            result_dict["edit_ratio"] = res["correct_prediction_ratio_edited"]
            for evaluation_metric in all_evaluation_metrics:
                ress = exact_evaluate.single_metric_evaluate_post(evaluation_metric, datas[i+inner_idx]
                        , model_name,editor.tok, edited_model,pre_res = pre_results[i+inner_idx][evaluation_metric] 
                        , device=device, fd = fd, editing_method=args.editing_method, subject=subject)
                matches_count = 0.
                ratio_count = 0.
                for res in ress:
                    if "locality" in evaluation_metric:
                        matches_count += int(res["exact_matching"] == "Original" or res["exact_matching"] == "Both") 
                        ratio_count += res["unchange_prediction_ratio"]
                    else:
                        matches_count += int(res["exact_matching"] == "Edited" or res["exact_matching"] == "Both")
                        ratio_count += res["correct_prediction_ratio_edited"]

                if len(ress) != 0:
                    result_dict[evaluation_metric+"_match"] = matches_count / len(ress)
                    result_dict[evaluation_metric+"_ratio"] = ratio_count / len(ress)
                else:
                    result_dict[evaluation_metric+"_match"] = "NULL"
                    result_dict[evaluation_metric+"_ratio"] = "NULL"
            all_results.append(result_dict)

        if i % 200 == 0 and i != 0:
            # Save every 200 edits
            result_df = pd.DataFrame.from_records(all_results)
            result_df.to_csv(output_path + "_df.tsv", index=False, sep="\t")

        if args.rollback and (i+1) % args.rollback_freq == 0:
            # Note: This might cause issues if not divisible, should be improved
            if args.save_edited_model:
                edited_model.save_pretrained(output_path + f"_model_at_{i}", return_pt=True)
            for roll_weights in reversed(all_roll_weights):
                editor.rollback(roll_weights, edited_model)
            all_roll_weights = []
        i += args.edit_size
    
    if fd is not None:
        print("|\n"*30, file=fd)
    result_df = pd.DataFrame.from_records(all_results)

    result_df.to_csv(output_path + "_df.tsv", index=False, sep="\t")
    
        
    if output_path is not None:
        fd.close()

# Example usage:
# nohup python edit_multi_with_eval.py --editing_method=MEMIT \
#     --hparams_dir=hparams/MEMIT/qwen2.5-1.5b-it \
#     --data_dir=data/diff_subject_same_format_final.json \
#     --rollback \
#     --edit_size=10 > llama_multi_MEMIT.out

if __name__ == "__main__":
    main()
