#!/usr/bin/env python
# coding: utf-8

# # Using a Vector Database to Recommend Movies
# 
# Vector search is certainly critical for generative AI, but also has lots of other interesting applications as well. One very common one is building personalized recommendations. In this exercise, we'll take a small diversion and build a quick movie recommender using a vector database.

# For this exercise we'll use the [MovieLens Latest Small Dataset](https://grouplens.org/datasets/movielens/latest/), which contains 100,000 ratings and 3,600 tags applied to 9,000 movies by 600 users. The strategy we'll use is to create embeddings for the movies based on the user ratings. Then if a user rated a particular movie highly, we'll recommend "similar" movies, as determined by the embeddings

# In[1]:


import lancedb

import numpy as np
import pandas as pd


# The dataset is included along with this exercise:

# In[2]:


get_ipython().system('ls ml-latest-small')


# ## Loading data
# 
# Let's start by reading in the `ratings.csv` file. We'll use this to compute the content embeddings

# In[3]:


ratings = pd.read_csv('./ml-latest-small/ratings.csv', header=0)
ratings


# ## Computing ratings
# 
# Use the ratings dataframe from above and create a new reviews dataframe of users (index) and movies (columns). Each entry (i, j) in the dataframe will be the rating that user_i gave to movie_j. If no such pair exists, then fill in the value 0.
# 
# **HINT** In Excel this would be called a pivot table
# 
# **SOLUTION** Given that the rating pairs are unique, we can just use the `pd.DataFrame.pivot` operation here and then fillna(0)

# In[4]:


reviewmatrix = ratings.pivot(index="userId", columns="movieId", values="rating").fillna(0)
reviewmatrix


# ## Computing embeddings
# 
# Now let's use [matrix factorization](https://www.cs.cmu.edu/~mgormley/courses/10601-s17/slides/lecture25-mf.pdf) to extract content embeddings.
# 
# Please compute the content embeddings from the reviewmatrix dataframe and name the result `embeddings`.
# 
# **HINT**
# 1. SVD is a popular matrix factorization technique
# 2. If you're not sure which of the SVD results to use as the content embeddings, look at the shape of the results
# 
# **SOLUTION**
# Numpy has an SVD function called `np.linalg.svd`. To get the embeddings, make sure `full_matrices=False`. Note that SVD returns u, s, and vh. Given the shape of the reviewmatrix, `v` is what we want here.

# In[5]:


matrix = reviewmatrix.values
_, _, vh = np.linalg.svd(matrix, full_matrices=False)
embeddings = vh.T


# ## Metadata
# 
# Read in the `movies.csv` and `links.csv` files and make sure it is aligned with the embeddings dataframe.
# 
# **HINT** pandas provides `reindex` functionality to help with data alignment

# In[6]:


movies = pd.read_csv('./ml-latest-small/movies.csv', header=0)
movies = movies.set_index("movieId").reindex(reviewmatrix.columns)
movies


# In[7]:


links = pd.read_csv('./ml-latest-small/links.csv', header=0)
links = links.set_index("movieId").reindex(reviewmatrix.columns)
links


# ## Create vector database table
# 
# Let's create a table with the following fields:
# 
# 1. an integer movie id field
# 2. a vector field of embeddings
# 3. a string field of genres
# 4. a string field for the movie title
# 5. an integer field for the imdb_id
# 
# First, we'll create a pydantic model named `Content` for these fields. For the vector field, use the `lancedb.pydantic.vector` as a shorthand for the field type. Note that you'll need to pass in the number of dimensions.

# In[8]:


from lancedb.pydantic import vector, LanceModel

class Content(LanceModel):
    movie_id: int
    vector: vector(embeddings.shape[1])
    genres: str
    title: str
    imdb_id: int
        
    @property
    def imdb_url(self) -> str:
        return f"https://www.imdb.com/title/tt{self.imdb_id}"


# Let's prepare a list of python dicts with all of the data

# In[9]:


values = list(zip(*[reviewmatrix.columns,
                    embeddings, 
                    movies["genres"], 
                    movies["title"], 
                    links["imdbId"], 
                    links["tmdbId"]]))
keys = Content.__annotations__.keys()
data = [dict(zip(keys, v)) for v in values]

data[0]


# Now please connect to the local database at ~/.lancedb
# and create the LanceDB table named "movielens_small".
# 
# **HINT** you've seen this in a previous exercise
# 
# **SOLUTION**
# 
# As is before, we'll call `lancedb.connect` then `db.create_table`.
# We'll have to format the data as a pyarrow Table using `pa.Table.from_pylist` with the data and the schema.

# In[10]:


import pyarrow as pa
db = lancedb.connect("~/.lancedb")
table_name = "movielens_small"
db.drop_table(table_name, ignore_missing=True)
data = pa.Table.from_pylist(data, schema=Content.to_arrow_schema())
table = db.create_table(table_name, data=data)


# ## Generating recommendations
# 
# Finally we're ready to generate recommendations based on content vector similarity.
# 
# For this exercise please fill in the rest of the function to generate recommendations
# 
# **HINT** It's easier if you use the pydantic integration to convert results
# 
# **SOLUTION**
# 1. we use the usual table.search() method to retrieve similar results
# 2. But here we convert the results to Content instances
# 3. Which then makes it very easy for us to return the 3 fields asked by the exercise

# In[11]:


def get_recommendations(title: str) -> list[(int, str, str)]:
    # First we retrieve the vector for the input title
    query_vector = (table.to_lance()
                    .to_table(filter=f"title='{title}'")["vector"].to_numpy()[0])
    # Please write the code to search for the 5 most similar titles
    results = table.search(query_vector).limit(5).to_pydantic(Content)
    # For each result, return the movie_id, title, and imdb_url
    return [(c.movie_id, c.title, c.imdb_url) for c in results]


# If a user watched the movie titled "Moana (2016)", what should we recommend to the user?

# In[12]:


get_recommendations("Moana (2016)")


# What about "Rogue One: A Star Wars Story (2016)"?

# In[13]:


get_recommendations("Rogue One: A Star Wars Story (2016)")


# Do these look reasonable? How would you improve this recommender system?

# In[ ]:




