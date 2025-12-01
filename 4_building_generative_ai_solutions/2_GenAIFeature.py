#!/usr/bin/env python
# coding: utf-8

# In this exercise, you'll capture input from a user, craft a prompt using the input, and send the prompt to the Open AI gpt-3.5-turbo model to generate a response.  
# 
# We are crafting a prompt that generates a social media post.  The input we'll collect from users is 
# - the name of a product
# - an audience persona 
# - and the cool feature of the product 
# to promote in the post. 

# In[1]:


# Importing the necessary library for OpenAI API
import openai
openai.api_base = "https://openai.vocareum.com/v1"

# Define your OpenAI API key 
api_key = "voc-17092073511266774228322687ad86658ff66.28260934"
openai.api_key = api_key


# Simulating a web form input in a Python notebook
# 
# In a real-world scenario, these values would come from user input in a web form

# In[2]:


# Hardcoded user input data
product_name = "EcoLight Smart Bulb"
cool_feature = "Energy-saving with customizable colors and voice control"
audience_persona = "Environmentally conscious homeowners"


# Add the form data to the text for a prompt

# In[3]:


# Creating the prompt
prompt = f"Create a catchy, clever 140 character social media post targeted toward {audience_persona} introducing and promoting a new {cool_feature} feature of {product_name}."
print(prompt)


# System messages describe the behavior of the AI assistant. 
# 
# User messages contain your prompt, or instructions for the model

# In[4]:


# Function to call the OpenAI GPT-3.5 API
def generate_social_media_post(prompt):
    try:
        # Calling the OpenAI API with a system message and our prompt in the user message content
        # Use openai.ChatCompletion.create for openai < 1.0
        # openai.chat.completions.create for openai > 1.0
        response = openai.ChatCompletion.create(
          model="gpt-3.5-turbo",
          messages=[
          {
            "role": "system",
            "content": "You are a social media influencer and writer. "
          },
          {
            "role": "user",
            "content": prompt
          }
          ],
        temperature=1,
        max_tokens=256,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0
        )
        # The response is a JSON object containing more information than the generated post. We want to return only the message content
        return response.choices[0].message.content
    except Exception as e:
        return f"An error occurred: {e}"

# Generating the social media post
generated_post = generate_social_media_post(prompt)

# Printing the output. 
print("Generated Social Media Post:")
print(generated_post)


# In[ ]:




