#!/usr/bin/env python
# coding: utf-8

# In[2]:


from transformers import AutoTokenizer


# # More Properties of Hugging Face's Tokenizers

# There are a lot of great features when using tokenizers in Hugging Face that can make it very simple to try out and use different models. Here we'll breifly discuss some properties that can be useful.

# We'll load a couple different models:
# 
# * `bert-base-cased` ([doc](https://huggingface.co/docs/transformers/model_doc/bert))
# * `xlm-roberta-base` ([doc](https://huggingface.co/docs/transformers/model_doc/xlm-roberta))
# * `google/pegasus-xsum` ([doc](https://huggingface.co/docs/transformers/model_doc/pegasus))
# * `allenai/longformer-base-4096` ([doc](https://huggingface.co/docs/transformers/model_doc/longformer))

# In[3]:


model_names = (
    'bert-base-cased',
    'xlm-roberta-base',
    'google/pegasus-xsum',
    'allenai/longformer-base-4096',
)

model_tokenizers = {
    model_name: AutoTokenizer.from_pretrained(model_name)
    for model_name in model_names
}


# #### `model_max_length`

# Many models that tokenizers are associated with can only take in a maximum number of tokens and so the tokenizer might not be equipped to encode a very long sequence. It might not always be relevant, but you can find this length with `.model_max_length`.

# In[4]:


for model_name, temp_tokenizer in model_tokenizers.items():
    max_length = temp_tokenizer.model_max_length
    print(f'{model_name}\n\tmax length: {max_length}')
    print('\n')


# #### Special Tokens

# We've already mentioned special tokens like the "unknown" token. Different models use different ways to distinguish special tokens and not all models cover all the special tokens since it's dependent on the model's task it was trained for.

# In[5]:


for model_name, temp_tokenizer in model_tokenizers.items():
    special_tokens = temp_tokenizer.all_special_tokens
    print(f'{model_name}\n\tspecial tokens: {special_tokens}')
    print('\n')


# Yout can also call the specific token you're interested in to see its representation.

# In[6]:


model_tokenizers['bert-base-cased'].unk_token


# In[7]:


for model_name, temp_tokenizer in model_tokenizers.items():
    print(f'{model_name}')
    print(f'\tUnknown: \n\t\t{temp_tokenizer.unk_token=}')
    print(f'\tBeginning of Sequence: \n\t\t{temp_tokenizer.bos_token=}')
    print(f'\tEnd of Sequence: \n\t\t{temp_tokenizer.eos_token=}')
    print(f'\tMask: \n\t\t{temp_tokenizer.mask_token=}')
    print(f'\tSentence Separator: \n\t\t{temp_tokenizer.sep_token=}')
    print(f'\tClass of Input: \n\t\t{temp_tokenizer.cls_token=}')
    print('\n')


# In[ ]:





# In[ ]:




