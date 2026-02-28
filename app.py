import streamlit as st
import pickle

# Load model and vectorizer
with open("fake_news_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


# UI
st.title("🎓 Fake News Detector for Students")
st.subheader("Helping students spot misinformation in online news and social media")
st.write("Paste a news article or headline below to check if it's FAKE or REAL.")


# Input
user_input = st.text_area("📝 Enter news text:", height=200)

if st.button("Check"):
    if user_input.strip():
        input_data = vectorizer.transform([user_input])
        prediction = model.predict(input_data)[0]
        confidence = model.decision_function(input_data)[0]

        if prediction == "FAKE":
            st.error("🚨 This looks like FAKE news. Be cautious!")
        else:
            st.success("✅ This looks like REAL news. Trusted source!")

        st.write(f"Confidence Score: {round(abs(confidence), 2)}")
    else:
        st.warning("Please enter some text to analyze.")


# Sidebar
st.sidebar.title("About This Project")
st.sidebar.info("This AI tool helps students differentiate between reliable and fake information.")
st.sidebar.markdown("""
### 📚 Tips to Spot Fake News
- Check the source credibility  
- Look for supporting evidence  
- Beware of sensational headlines  
- Cross‑verify with trusted outlets  
""")


# Social Links
st.sidebar.markdown("### 🔗 Connect with Me")
st.sidebar.markdown("[LinkedIn](https://www.linkedin.com/in/rupsa-nandy-81b2422a2/)")
st.sidebar.markdown("[GitHub](https://github.com/heyiamrupsa)")
