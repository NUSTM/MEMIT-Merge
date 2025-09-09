#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com

model=$1
data_path=$2
datatype=$3
edit_met=$4
aug_batch_edit=$5
# if [ $model != 'gpt2-xl' ] && [ $model != 'gemma-1.1' ] && [ $model != 'llama-7b' ] && [ $model != 'llama-7b-it' ]
# then
#     echo "Unsupported model type"
#     exit 1
# fi

command_str="
python edit_multi_with_eval.py \
--editing_method=$edit_met \
--hparams_dir=./hparams/$edit_met/$model \
--data_dir=$data_path \
--datatype=$datatype \
--rollback"
# edit_met='ROME'
if [ "$aug_batch_edit" = 'noaug_batch_edit' ]
then
    command_str="${command_str} --no-aug_batch_edit"
fi

# for edit_met in ROME MEMIT LoRA GRACE; do
# for edit_met in ROME R-ROME Z-ROME; do
# for edit_met in ROME ; do
# for edit_met in LoRA MEMIT-Merge K-MEMIT ROME MEMIT ; do
# for edit_met in K-MEMIT; do
echo "======== edit $model using $edit_met at $data_path with $rollback ========="
# for freq in 36 68; do
# for edit_size in 1 2 5 10 20; do
# for edit_size in  1 2 5 10 30 50 80 100; do
for edit_size in 1 2 5 10 50 100; do
# for edit_size in  1 2 5 10 20 30 50 100; do
    echo "========================= $edit_met edit rollback at edit_size: $edit_size ========================="
    command_str_eval="${command_str} --edit_size=$edit_size"
    echo $command_str_eval
    eval $command_str_eval
done
