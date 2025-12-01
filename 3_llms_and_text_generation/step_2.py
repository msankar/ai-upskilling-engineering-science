#!/usr/bin/env python
# coding: utf-8

# # Step 2: Finding Relevant Data

# Add your API key to the cell below then run it.

# In[7]:


import openai
openai.api_base = "https://openai.vocareum.com/v1"
openai.api_key = "voc-.28260934"


# The code below loads in the embeddings you previously created. Run it as-is.

# In[8]:


import numpy as np
import pandas as pd

df = pd.read_csv("embeddings.csv", index_col=0)
df["embeddings"] = df["embeddings"].apply(eval).apply(np.array)
df


# ## TODO 1: Create Embeddings for the User's Question
# 
# In the previous exercise, you were given the code to create embeddings for everything in the dataset. Now your task is to create embeddings for just one string: the user's question. Assign the result to the variable `question_embeddings`. This variable should contain a list of 1,536 floating point numbers, and the provided code will print the first 100 once `question_embeddings` has been created correctly.
# 
# If you're getting stuck, you can click to reveal the solution then copy and paste this into the cell below.
# 
# ---
# 
# <details>
#     <summary style="cursor: pointer"><strong>Solution (click to show/hide)</strong></summary>
# 
# ```python
# EMBEDDING_MODEL_NAME = "text-embedding-ada-002"
# USER_QUESTION = """What were the estimated damages of the 2023 \
# Turkey-Syria earthquake?"""
# 
# # Generate the embedding response
# response = openai.Embedding.create(
#     input=USER_QUESTION,
#     engine=EMBEDDING_MODEL_NAME
# )
# 
# # Extract the embeddings from the response
# question_embeddings = response["data"][0]["embedding"]
# 
# print(question_embeddings[:100])
# ```
# 
# </details>

# In[ ]:


EMBEDDING_MODEL_NAME = "text-embedding-ada-002"
USER_QUESTION = """What were the estimated damages of the 2023 \
Turkey-Syria earthquake?"""

# Generate the embedding response
response = openai.Embedding.create(
    input=USER_QUESTION,
    engine=EMBEDDING_MODEL_NAME
)

# Extract the embeddings from the response
question_embeddings = response["data"][0]["embedding"]

print(question_embeddings[:100])


# ## TODO 2: Find Cosine Distances

# Create a new list called `distances`, which represents the cosine distances between `question_embeddings` and each value in the `'embeddings'` column of `df`.
# 
# If you're getting stuck, you can click to reveal the solution then copy and paste this into the cell below.
# 
# ---
# 
# <details>
#     <summary style="cursor: pointer"><strong>Solution (click to show/hide)</strong></summary>
# 
# ```python
# from openai.embeddings_utils import distances_from_embeddings
# 
# # Create a list containing the distances from question_embeddings
# distances = distances_from_embeddings(
#     question_embeddings,
#     df["embeddings"],
#     distance_metric="cosine"
# )
# 
# print(distances[:100])
# ```
# 
# </details>

# In[9]:


from openai.embeddings_utils import distances_from_embeddings

# Create a list containing the distances from question_embeddings
distances = distances_from_embeddings(
    question_embeddings,
    df["embeddings"],
    distance_metric="cosine"
)

print(distances[:100])


# ## Sorting by Distance
# 
# The code below uses the `distances` list to update `df` then sorts `df` to find the most related rows. Shorter distance means more similarity, so we'll use an ascending sorting order. Run the cell below as-is.

# In[10]:


df["distances"] = distances
df.sort_values(by="distances", ascending=True, inplace=True)
df.head(5)


# Great, now we have the dataset sorted from most relevant to least relevant! Let's save this as a CSV so we can load it in the next step and compose a custom prompt.
# 
# Run the cell below as-is.

# In[11]:


df.to_csv("distances.csv")


# In[ ]:




