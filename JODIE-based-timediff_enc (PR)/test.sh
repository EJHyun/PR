#!/bin/bash

: '
$ ./run.sh wikipedia JODIE 0
$ ./run.sh reddit JODIE 0
$ ./run.sh lastfm JODIE 0
$ ./run.sh douban_movie JODIE 0
'

network=$1
model=$2
gpu=$3

# python train.py --network $network --model $model --epochs 100 --gpu $gpu >> ./log/${network}_${model}.log

python test.py --network $network --model $model --gpu $gpu

python alert.py --script "${network}_${model}"