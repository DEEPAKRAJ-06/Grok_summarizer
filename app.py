import streamlit as st
from groq import Groq
import pandas as pd
import os
from dotenv import load_dotenv

# Load API key
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=groq_api_key)

st.set_page_config(page_title="Call Analysis with Groq", page_icon="☎️", layout="centered")

st.markdown(
    "<h2 style='text-align:center; color:#6C4AB6;'>☎️ Customer Call Analysis App</h2>",
    unsafe_allow_html=True,
)
st.caption("Summarize customer calls and extract sentiment using Groq API. Paste a transcript and receive instant analysis!")

# Input form
with st.form("analysis_form"):
    transcript = st.text_area(
        "Paste or write the call transcript here (include speaker labels):",
        height=250,
        placeholder="e.g. **Agent:** Hello, thank you for calling...\n\n**Customer:** Hi, I have a problem...",
    )
    submitted = st.form_submit_button("Analyze Call")

# Provide space for results
if submitted and transcript.strip():
    with st.spinner("Analyzing call..."):

        few_shot_examples = """
Transcript:
**Agent:** Hello, thank you for calling QuickKart support. My name is Priya. How can I help you today?

**Customer:** Hi Priya. I ordered a wireless mouse last week, but it still hasn’t arrived. The tracking link hasn’t updated in three days.

**Agent:** I’m sorry about the delay. May I have your order number to look into this further?

**Customer:** Yes, it’s 4578123.

**Agent:** Thank you. I see your package was delayed due to logistics issues. I apologize for the inconvenience. We expect it to arrive in the next two days. Would you like me to send you the updated tracking details?

**Customer:** Yes, that would be helpful. I needed the mouse for work, so the delay was a real hassle.

**Agent:** I understand, and I apologize again. As compensation, I’d like to offer you a discount on your next purchase. I’ll also share the updated tracking details by email right away.

**Customer:** Thanks, Priya. I appreciate your help.

**Agent:** Of course! Is there anything else I can assist you with?

**Customer:** No, that’s all for now.

**Agent:** Thank you for calling QuickKart. Have a great day!

Summary: Customer inquired about a delayed wireless mouse delivery. Agent apologized, provided new tracking info, and offered compensation. The customer was satisfied with the resolution.
Sentiment: Frustrated/Neutral

Transcript:
**Agent:** Hello, you’ve reached AquaPure Filters. How can I help you today?

**Customer:** Hi, I ordered a replacement water filter, but received the wrong size.

**Agent:** I’m sorry for the mix-up. Could you provide your order number?

**Customer:** It's #WK20231245.

**Agent:** Thanks. I see the error. We’ll ship the correct filter today and arrange pickup of the incorrect item. You’ll get an email confirmation.

**Customer:** That’s perfect. Appreciate the fast fix.

**Agent:** You're welcome! Anything else I can assist you with?

**Customer:** No, that's all. Thanks for the help.

**Agent:** Have a good day!

Summary: Customer received the wrong product. Agent apologized, arranged for quick replacement and pickup, and the customer was pleased with the prompt service.
Sentiment: Relieved/Positive
"""

        prompt = (
            "Given several labeled customer service call transcript examples, "
            "summarize the next conversation in 1 sentence and classify the customer's sentiment "
            "by returning both their primary emotion and its class as (Positive, Neutral, or Negative). "
            "Pay attention to the style of the examples. "
            + few_shot_examples +
            "\nTranscript:\n" + transcript +
            "\nReturn only:\nSummary: <summary>\nSentiment: <emotion>/<sentiment-class>"
        )

        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are an expert analyst of customer calls."},
                {"role": "user", "content": prompt},
            ],
            model="llama-3.3-70b-versatile",
        )
        result = response.choices[0].message.content

        # Simple parsing
        summary, sentiment = "", ""
        for line in result.split('\n'):
            if line.lower().startswith("summary:"):
                summary = line.split(":",1)[1].strip()
            if line.lower().startswith("sentiment:"):
                sentiment = line.split(":",1)[1].strip()

        st.markdown("### 📝 Transcript")
        st.code(transcript, language="markdown")
        st.markdown(f"### ✨ Summary\n> {summary}")
        st.markdown(f"### 💡 Sentiment\n> **{sentiment}**")

        # Optionally save to CSV
        out_df = pd.DataFrame(
            [{"Transcript": transcript, "Summary": summary, "Sentiment": sentiment}]
        )
        csv = out_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download call_analysis.csv",
            data=csv,
            file_name="call_analysis.csv",
            mime="text/csv",
        )

else:
    st.info("Paste a call transcript and click 'Analyze Call' to get started.")

st.markdown("---")
st.caption("Built with Streamlit & Groq API · Made by Deepak Raj")