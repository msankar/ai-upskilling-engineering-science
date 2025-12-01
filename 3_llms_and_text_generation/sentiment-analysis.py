#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os

os.environ["OPENAI_API_KEY"] = "voc-17092073511266774228322687ad86658ff66.28260934"
os.environ["OPENAI_API_BASE"] = "https://openai.vocareum.com/v1"


# In[2]:


# from langchain.llms import OpenAI - This has been deprecated since initial recording
from langchain.chat_models import ChatOpenAI # this is the new import statement
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field, NonNegativeInt
from typing import List
from random import sample 
from langchain.document_loaders.csv_loader import CSVLoader

loader = CSVLoader(file_path='./tv-reviews.csv')
data = loader.load()

print(data)


# In[3]:


model_name = 'gpt-3.5-turbo'
# llm = OpenAI(model_name=model_name, temperature=0) - This has been replaced with the next line of code
llm = ChatOpenAI()

class ReviewSentiment(BaseModel):
    positives: List[NonNegativeInt] = Field(description="index of a positive TV review, starting from 0")
    negatives: List[NonNegativeInt] = Field(description="index of a negative TV review, starting from 0")
        
parser = PydanticOutputParser(pydantic_object=ReviewSentiment)
print(parser.get_format_instructions())


# In[4]:


prompt = PromptTemplate(
    template="{question}\n{format_instructions}\nContext: {context}",
    input_variables=["question", "context"],
    partial_variables={"format_instructions": parser.get_format_instructions},
)
question = """
    Classify TV reviews provided in the context into positive and negative. 
    Only use the reviews provided in this context, do not make up new reviews or use any existing information you know about these TVs. 
    If there are no positive or negative reviews, output an empty JSON array. 
"""

reviews_to_classify = sample(data, 3)
context = '\n'.join(review.page_content for review in reviews_to_classify)

query = prompt.format(context = context, question = question)
print(query)


# In[5]:


output = llm.predict(query) #the "predict" has been added
print(output)
result = parser.parse(output)
print(result)
print("Positives:\n" + "\n".join([reviews_to_classify[i].page_content for i in result.positives]))
print("Negatives:\n" + "\n".join([reviews_to_classify[i].page_content for i in result.negatives]))


# In[ ]:




