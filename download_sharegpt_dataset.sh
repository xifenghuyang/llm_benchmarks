#!/bin/bash
set -e
set -x
git lfs install
git clone https://www.modelscope.cn/datasets/otavia/ShareGPT_Vicuna_unfiltered.git models/ShareGPT_Vicuna_unfiltered
