#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# In[4]:


# Load dataset (Pima Indians Diabetes Dataset example)
data = pd.read_csv(r"C:\Users\gayat\OneDrive\Desktop\diabetes streamlit\diabetes.csv")
data


# In[6]:


# Features and target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]
X


# In[7]:


y


# In[8]:


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# In[9]:


X_train


# In[10]:


# Create ML pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])


# In[11]:


pipeline


# In[12]:


# Train model
pipeline.fit(X_train, y_train)


# In[13]:


# Evaluate model
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model accuracy:", accuracy)


# In[14]:


# Save trained model
with open("diabetes_model.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("diabetes_model.pkl file created successfully")


# In[ ]:




