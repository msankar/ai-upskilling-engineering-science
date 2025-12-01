#!/usr/bin/env python
# coding: utf-8

# # Custom Chatbot Project

# 
# Building a custom OpenAI chatbot with ML Driven Prompt Engineering
# I wanted to ask questions about British royal events that happened in 2023 particularly about King Charles III's coronation. So I picked the 2023 Wiki data.

# ### ATTRIBUTION
# Case Study workbook in Week 4.24 Course 3 of 

# ### Step 0: Inspecting Non-Customized Results
# Before we perform any prompt engineering, let's ask the OpenAI model some questions and see how it answers.

# In[1]:


import openai
openai.api_base = "https://openai.vocareum.com/v1"
open_api_key = "YOUR_API_KEY"


# In[3]:


coronation_prompt = """
Question: "Where did King Charles III coronation happen?"
Answer:
"""
initial_coronation_answer = openai.Completion.create(
    model="gpt-3.5-turbo-instruct",
    prompt=coronation_prompt,
    max_tokens=150
)["choices"][0]["text"].strip()
print(initial_coronation_answer)


# In[4]:


queen_prompt = """
Question: "Who is King Charles' queen?"
Answer:
"""
initial_queen_answer = openai.Completion.create(
    model="gpt-3.5-turbo-instruct",
    prompt=queen_prompt,
    max_tokens=150
)["choices"][0]["text"].strip()
print(initial_queen_answer)


# ## Data Wrangling
# 
# TODO: In the cells below, load your chosen dataset into a `pandas` dataframe with a column named `"text"`. This column should contain all of your text data, separated into at least 20 rows.

# In[5]:


import openai
import numpy as np
import pandas as pd
openai.api_base = "https://openai.vocareum.com/v1"
open_api_key = "YOUR_API_KEY"


# In[6]:


# # Step 1: Prepare Dataset
# Loading and Wrangling Data
# **The data should be loaded into a pandas `DataFrame` called `df` where each row represents a text sample, and there is only one column, `"text"`, which contains the raw text data.**
# In this particular case we are collecting data from [the Wikipedia page for the year 2023](https://en.wikipedia.org/wiki/2023) and performing some data wrangling to get it into the appropriate format.

from dateutil.parser import parse
import pandas as pd
import requests

# Get the Wikipedia page for "2023" since OpenAI's models stop in 2021
resp = requests.get("https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exlimit=1&titles=2023&explaintext=1&formatversion=2&format=json")

# Load page text into a dataframe
df = pd.DataFrame()
df["text"] = resp.json()["query"]["pages"][0]["extract"].split("\n")

# Clean up text to remove empty lines and headings
df = df[(df["text"].str.len() > 0) & (~df["text"].str.startswith("=="))]

# In some cases dates are used as headings instead of being part of the
# text sample; adjust so dated text samples start with dates
prefix = ""
for (i, row) in df.iterrows():
    # If the row already has " - ", it already has the needed date prefix
    if " – " not in row["text"]:
        try:
            # If the row's text is a date, set it as the new prefix
            parse(row["text"])
            prefix = row["text"]
        except:
            # If the row's text isn't a date, add the prefix
            row["text"] = prefix + " – " + row["text"]
df = df[df["text"].str.contains(" – ")]
df


# ### Generating Embeddings
# We'll use the Embedding tooling from OpenAI documentation here to create vectors representing each row of our custom dataset.
# 
# In order to avoid a RateLimitError we'll send our data in batches to the Embedding.create function.

# In[7]:


EMBEDDING_MODEL_NAME = "text-embedding-ada-002"
batch_size = 100
embeddings = []
for i in range(0, len(df), batch_size):
    # Send text data to OpenAI model to get embeddings
    response = openai.Embedding.create(
        input=df.iloc[i:i+batch_size]["text"].tolist(),
        engine=EMBEDDING_MODEL_NAME
    )
    
    # Add embeddings to list
    embeddings.extend([data["embedding"] for data in response["data"]])

# Add embeddings list to dataframe
df["embeddings"] = embeddings
df


# In order to avoid having to run that code again in the future, we'll save the generated embeddings as a CSV file.

# In[8]:


df.to_csv("embeddings.csv")


# In[9]:


get_ipython().system(' ls')


# ### Step 2: Create a Function that Finds Related Pieces of Text for a Given Question
# 
# What we are implementing here is similar to a search engine or recommendation algorithm. We want to sort all of the rows of our dataset from least relevant to most relevant.
# 
# This will use the embeddings that we generated previously in order to compare the vectorized version of our question to the vectorized versions of the rows of the dataset.

# In[10]:


from openai.embeddings_utils import get_embedding, distances_from_embeddings

def get_rows_sorted_by_relevance(question, df):
    """
    Function that takes in a question string and a dataframe containing
    rows of text and associated embeddings, and returns that dataframe
    sorted from least to most relevant for that question
    """
    
    # Get embeddings for the question text
    question_embeddings = get_embedding(question, engine=EMBEDDING_MODEL_NAME)
    
    # Make a copy of the dataframe and add a "distances" column containing
    # the cosine distances between each row's embeddings and the
    # embeddings of the question
    df_copy = df.copy()
    df_copy["distances"] = distances_from_embeddings(
        question_embeddings,
        df_copy["embeddings"].values,
        distance_metric="cosine"
    )
    
    # Sort the copied dataframe by the distances and return it
    # (shorter distance = more relevant so we sort in ascending order)
    df_copy.sort_values("distances", ascending=True, inplace=True)
    return df_copy


# In[11]:


#Let's test that out for questions - Example 1
get_rows_sorted_by_relevance("Where did King Charles III coronation happen?", df)


# In[12]:


#Let's test that out for questions - Example 2
get_rows_sorted_by_relevance("Who is King Charles' queen?", df)


# ## Custom Query Completion
# 
# TODO: In the cells below, compose a custom query using your chosen dataset and retrieve results from an OpenAI `Completion` model. You may copy and paste any useful code from the course materials.

# In[13]:


# Step 3: Create a Function that Composes a Text Prompt
# 
# Building on that sorted list of rows, we're going to select the create a text prompt that provides context to a `Completion` model in order to help it answer a question. The outline of the prompt looks like this:

# ```
# Answer the question based on the context below, and if the
# question can't be answered based on the context, say "I don't
# know"
# 
# Context:
# 
# {context}
# 
# ---
# 
# Question: {question}
# Answer:
# ```
# We want to fit as much of our dataset as possible into the "context" part of the prompt without exceeding the number of tokens allowed by the `Completion` model, which is currently 4,000. So we'll loop over the dataset, counting the tokens as we go, and stop when we hit the limit. Then we'll join that list of text data into a single string and add it to the prompt.

import tiktoken

def create_prompt(question, df, max_token_count):
    """
    Given a question and a dataframe containing rows of text and their
    embeddings, return a text prompt to send to a Completion model
    """
    # Create a tokenizer that is designed to align with our embeddings
    tokenizer = tiktoken.get_encoding("cl100k_base")
    
    # Count the number of tokens in the prompt template and question
    prompt_template = """
Answer the question based on the context below, and if the question
can't be answered based on the context, say "I don't know"

Context: 

{}

---

Question: {}
Answer:"""
    
    current_token_count = len(tokenizer.encode(prompt_template)) + \
                            len(tokenizer.encode(question))
    
    context = []
    for text in get_rows_sorted_by_relevance(question, df)["text"].values:
        
        # Increase the counter based on the number of tokens in this row
        text_token_count = len(tokenizer.encode(text))
        current_token_count += text_token_count
        
        # Add the row of text to the list if we haven't exceeded the max
        if current_token_count <= max_token_count:
            context.append(text)
        else:
            break

    return prompt_template.format("\n\n###\n\n".join(context), question)
    


# Now let's test that out! We'll use a max_token_count below the actual limit just to keep the output shorter and more readable.

# In[14]:


print(create_prompt("Who is King Charles queen?", df, 200))


# In[15]:


print(create_prompt("Where did King Charles III coronation happen?", df, 100))


# ### Step 4: Create a Function that Answers a Question¶
# Our final step is to send that text prompt to a Completion model and parse the model output!

# In[16]:


COMPLETION_MODEL_NAME = "gpt-3.5-turbo-instruct"

def answer_question(
    question, df, max_prompt_tokens=1800, max_answer_tokens=150
):
    """
    Given a question, a dataframe containing rows of text, and a maximum
    number of desired tokens in the prompt and response, return the
    answer to the question according to an OpenAI Completion model
    
    If the model produces an error, return an empty string
    """
    
    prompt = create_prompt(question, df, max_prompt_tokens)
    
    try:
        response = openai.Completion.create(
            model=COMPLETION_MODEL_NAME,
            prompt=prompt,
            max_tokens=max_answer_tokens
        )
        return response["choices"][0]["text"].strip()
    except Exception as e:
        print(e)
        return ""
        


# Now test it out!

# In[17]:


custom_coronation_answer = answer_question("Where did King Charles III coronation happen?", df)
print(custom_coronation_answer)


# In[18]:


custom_queen_answer = answer_question("Who is King Charles queen?", df)
print(custom_queen_answer)


# ## Custom Performance Demonstration
# 
# TODO: In the cells below, demonstrate the performance of your custom query using at least 2 questions. For each question, show the answer from a basic `Completion` model query as well as the answer from your custom query.

# ### Question 1

# In[21]:


coronation_prompt = """
Question: "Where did King Charles III coronation happen?"
Answer:
"""
initial_coronation_answer = openai.Completion.create(
    model="gpt-3.5-turbo-instruct",
    prompt=coronation_prompt,
    max_tokens=150
)["choices"][0]["text"].strip()
print(initial_coronation_answer)


# In[22]:


custom_coronation_answer = answer_question("Where did King Charles III coronation happen?", df)
print(custom_coronation_answer)


# ### Question 2

# In[23]:


cost_prompt = """
Question: "Who is King Charles' queen?"
Answer:
"""
initial_cost_answer = openai.Completion.create(
    model="gpt-3.5-turbo-instruct",
    prompt=cost_prompt,
    max_tokens=150
)["choices"][0]["text"].strip()
print(initial_cost_answer)


# In[25]:


custom_cost_answer = answer_question("Who is King Charles' queen?", df)
print(custom_cost_answer)


# ### Conclusion
# 
# * The custom prompt questions came back with the correct answers for the following reasons.
# * The model responded with the correct information when we provided it a relevant dataset. In this case wiki page of 2023 which was relevant to King Charles III inauguration.
# * The Large Language Model we chose is not trained with data beyond 2022. So it is not aware of King Charles' coronation. After providing the relevant dataset it is able to come back with right answers.

# In[ ]:




