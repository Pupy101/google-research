#!/bin/bash
# Copyright 2025 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

python -m instruction_following_eval.generate_pro

FILE=./instruction_following_eval/data/input_respose_giga_pro.jsonl
if [ -f $FILE ]; then
  python -m instruction_following_eval.evaluation_main \
    --input_data=./instruction_following_eval/data/input_data.jsonl \
    --input_response_data=$FILE \
    --output_dir=./instruction_following_eval/data/
fi

python -m instruction_following_eval.generate_max

FILE=./instruction_following_eval/data/input_respose_giga_max.jsonl
if [ -f $FILE ]; then
  python -m instruction_following_eval.evaluation_main \
    --input_data=./instruction_following_eval/data/input_data.jsonl \
    --input_response_data=$FILE \
    --output_dir=./instruction_following_eval/data/
fi

exit 0
