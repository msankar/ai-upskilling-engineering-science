#!/usr/bin/env python
# coding: utf-8

# In[1]:


from transformers import AutoTokenizer


# # Using Hugging Face Tokenizers

# ### Loading Tokenizer

# In this notebook, we'll explore Hugging Face's tokenizers by using a pretrained
# model. Hugging Face has many tokenizers available that have already been trained
# for specific models and tasks!

# In[2]:


# Choose a pretrained tokenizer to use
my_tokenizer = AutoTokenizer.from_pretrained('bert-base-cased')


# ## Encoding: Text to Tokens

# ### Tokens: String Representations

# In[3]:


# Simple method getting tokens from text
raw_text = '''Rory's shoes are magenta and so are Corey's but they aren't nearly as dark!'''
tokens = my_tokenizer.tokenize(raw_text)

print(tokens)


# In[4]:


# This method also returns special tokens depending on the pretrained tokenizer
detailed_tokens = my_tokenizer(raw_text).tokens()

print(detailed_tokens)


# ### Tokens: Integer ID Representations

# In[5]:


# Way to get tokens as integer IDs
print(my_tokenizer.encode(raw_text))


# In[6]:


print(detailed_tokens)

# Tokenizer method to get the IDs if we already have the tokens as strings
detailed_ids = my_tokenizer.convert_tokens_to_ids(detailed_tokens)
print(detailed_ids)


# Another way can look a little complex but can be useful when working with
# tokenizers for certain tasks.

# In[7]:


# Returns an object that has a few different keys available
my_tokenizer(raw_text)


# In[8]:


# focus on `input_ids` which are the IDs associated with the tokens.
print(my_tokenizer(raw_text).input_ids)


# ## Decoding: Tokens to Text

# We of course can use the tokenizer to go from token IDs to tokens and back to text!

# In[9]:


# Integer IDs for tokens
ids = my_tokenizer.encode(raw_text)

# The inverse of the .enocde() method: .decode()
my_tokenizer.decode(ids)


# In[10]:


# To ignore special tokens (depending on pretrained tokenizer)
my_tokenizer.decode(ids, skip_special_tokens=True)


# In[11]:


# List of tokens as strings instead of one long string
my_tokenizer.convert_ids_to_tokens(ids)


# ## A Note on the Unknown

# > One thing to consider is if a string is outside of the tokenizer's vocabulary,
# > also known as an "unkown" token.
# > 
# > They are typically represented with `[UNK]` or
# > some other similar variant.
# 
# 
# <!--
# If the tokenizer encoded the text so each character was a token (which is
# actually not as easy as it sounds), then it would be impossible to have an
# "unknown" token. Word-based tokenization will always be in danger of having 
# "unknown" tokens since it's virtually impossible to have every possible word (
# and "non-word") in its vocabulary!
# 
# And so you might think that subword tokenization wouldn't have an issue with
# "unknown" tokens. And although there are fewer than word-based tokenization, it
# does happen!
# 
# --------------------------------------------------------------------------------
# 
# Tokenizers are specific so it's important to use a tokenizer that will recognize
# most of the text you're working with! For example, a lot of tokenizers might not
# consider emoji as tokens but could be really important if emoji are especially
# numerous in your data (like a corpus of chat messages)!
# 
# If you're seeing a lot of "unknown" tokens with the text you're working with,
# might consider using a different tokenizer appropiate for the task. Or it's also
# possible to fine-tune a pretrained model or train one from scratch!
# 
# -->

# In[12]:


phrase = '🥱 the dog next door kept barking all night!!'
ids = my_tokenizer.encode(phrase)
print(phrase)
print(my_tokenizer.convert_ids_to_tokens(ids))
print(my_tokenizer.decode(ids))


# In[13]:


phrase = '''wow my dad thought mcdonalds sold tacos \N{SKULL}'''
ids = my_tokenizer.encode(phrase)
print(phrase)
print(my_tokenizer.convert_ids_to_tokens(ids))
print(my_tokenizer.decode(ids))


# In[ ]:




