#!/usr/bin/env python
# coding: utf-8

# In this exercise, you are tasked with creating an application that aggregates and summarizes restaurant reviews. Users will provide the name of a restaurant and the type of cuisine, and the application will generate a summary of the most prevalent sentiments found in online reviews for that specific restaurant and cuisine type.
# 
# **Solution** 
# 
# Develop a prompt template that guides the LLM to generate a concise, sentiment-focused summary based on user inputs: the restaurant name and the type of cuisine.
# 
# This is only an example solution.  Because prompts are natural language and the model's output is variable, your prompt may be different and you'll recieve different responses. 
# 
# Experiment with different inputs and prompts to evaluate the model's response. 

# **Understand the User Inputs**
# 
# Identify the essential user inputs for this task. In this scenario, you need:
# - Restaurant Name
# - Cuisine Type
# - Can you think of others to make your prompt more specific or flexible? 

# In[1]:


# Create variables to store the user inputs
restaurant_name = "Alinea"
cuisine_type = "new american"


# **Craft the Prompt**
# 
# Compose a clear, concise instruction that will direct the LLM to generate a sentiment-focused summary for the specified restaurant and cuisine.
#  - The prompt should be specific enough to guide the LLM towards the desired output 
#  - But also flexible enough to handle a range of restaurants and cuisines.

# In[2]:


prompt = "Provide a summary of customer sentiments for Alinea, focusing on their new american dishes. Highlight key sentiments and mention any standout dishes or services. "


# **Create the Prompt Template**
# 
# Design a template that integrates the user inputs into the LLM prompt.
# Use brackets {} to denote where the user inputs should be placed. This makes the template dynamic, allowing for different restaurant names and cuisine types to be inserted into the prompt.

# In[3]:


prompt_template = f"Provide a summary of customer sentiments for {restaurant_name}, focusing on their {cuisine_type} dishes. Highlight key sentiments and mention any standout dishes or services. "
print(prompt_template)


# In[4]:


# Importing the necessary library for OpenAI API
import openai
openai.api_base = "https://openai.vocareum.com/v1"

# Define your OpenAI API key 
api_key = "YOUR_API_KEY"
openai.api_key = api_key


# System messages describe the behavior of the AI assistant. 
# 
# User messages contain your prompt, or instructions for the model

# In[5]:


# Function to call the OpenAI GPT-3.5 API
def generate_restaurant_review(prompt_template):
    try:
        # Calling the OpenAI API with a system message and our prompt in the user message content
        # Use openai.ChatCompletion.create for openai < 1.0
        # openai.chat.completions.create for openai > 1.0
        response = openai.ChatCompletion.create(
          model="gpt-3.5-turbo",
          messages=[
          {
            "role": "system",
            "content": "You are a restaurant critic. You are writing about reviews of restaurants. "
          },
          {
            "role": "user",
            "content": prompt_template
          }
          ],
        temperature=1,
        max_tokens=256,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0
        )
        # The response is a JSON object containing more information than the generated review. We want to return only the message content
        return response.choices[0].message.content
    except Exception as e:
        return f"An error occurred: {e}"

# Generating the response from the model
review_summary = generate_restaurant_review(prompt_template)

# Printing the output. 
print("Generated review:")
print(review_summary)


# This solution generated the following response: 
# 
# "Generated review:
# 
# Alinea, known for its innovative and contemporary dining experience, has been receiving an overwhelming amount of positive customer sentiments for its new American dishes. Patrons have been left impressed with the restaurant's unique takes on traditional American flavors, resulting in a remarkable and memorable dining experience.
# 
# One key sentiment expressed by customers is the exceptional creativity and execution of Alinea's new American dishes. Diners are raving about the innovative combinations of ingredients and the expertly crafted flavors that are both surprising and delightful. The restaurant's ability to bring out the essence of traditional American cuisine while adding its own modern twist has been widely praised.
# 
# Standout dishes at Alinea include the Roasted Beet Salad with goat cheese foam and candied pecans. This dish has received rave reviews for its beautiful presentation and incredible balance of flavors. The Chef's interpretation of classic beef and potatoes with the Beef Short Rib with truffle pomme purée has also impressed many customers, who have remarked on the tenderness of the meat and the heavenly truffle-infused mash.
# 
# In addition to the outstanding dishes, patrons have highlighted the impeccable service at Alinea. The staff is knowledgeable, attentive, and goes above and beyond to ensure that each guest has an unforgettable dining experience. From guiding customers through the culinary"
# 
# - The response is truncated due to max_tokens value, it limits the response of the model to 256 tokens.   
