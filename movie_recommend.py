import streamlit as st
import joblib
import re
import requests

def mycleaning(doc):
    return re.sub("[^a-zA-Z0-9 ]","",doc).lower()

df=joblib.load("dataset.pkl")
model=joblib.load("movie_model.pkl")
tv=joblib.load("movie_vectorizer.pkl")

movie=st.selectbox("Select a movies",df.name)
if movie:
    index=df[df.name==movie].index[0]

    vector=tv.transform([df.loc[index].values[2]])
    distances,indexes=model.kneighbors(vector,n_neighbors=6)

    mid=df.loc[indexes[0][1:]].movie_id.values
    mname=df.loc[indexes[0][1:]].name.values

    for m,i in zip(mname,mid):
        st.write(m)
        api=f"http://www.omdbapi.com/?i={i}&apikey=48972038"
        resp=requests.get(api)
        data=resp.json()
        poster=data['Poster']
        st.image(poster)