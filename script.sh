export CUDA_VISIBLE_DEVICES=4,5,6,7
export NGPUS=4

taskset --cpu-list 1-40 python eval.py