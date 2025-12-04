import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import json
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Page config
st.set_page_config(
    page_title="Intelligent Wealth Advisory",
    page_icon="💼",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2196f3;
        margin-bottom: 1rem;
    }
    .summary-box {
        background-color: #e8f5e9;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #4caf50;
        margin: 0.5rem 0;
    }
    .insight-box {
        background-color: #fff3e0;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #ff9800;
        margin: 0.5rem 0;
    }
    .priority-high {
        background-color: #ffebee;
        color: #c62828;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .priority-medium {
        background-color: #fff9c4;
        color: #f57f17;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize LLM
@st.cache_resource
def get_llm():
    return ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.3,
        api_key=os.getenv("OPENAI_API_KEY")
    )

# Analysis function
def analyze_transcript(transcript):
    llm = get_llm()
    
    # Step 1: Filter and extract key points
    filter_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert wealth advisor assistant. 
        Analyze the conversation transcript and extract ONLY financially relevant information.
        Remove small talk about weather, sports, casual greetings.
        Keep any mentions of: money, investments, purchases, life events, family changes, business updates.
        Return a JSON with:
        - "key_points": list of important points extracted
        - "filtered_out": list of topics removed as irrelevant"""),
        ("user", "Transcript:\n{transcript}")
    ])
    
    # Step 2: Generate insights and recommendations
    insights_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a senior wealth advisor. Based on the key points, identify:
        1. Financial opportunities (investments, loans, products)
        2. Client needs (explicit or implicit)
        3. Recommended actions for the advisor
        
        Return JSON with:
        - "insights": list of objects with {category, detail, recommendation, priority}
        Priority should be "High" or "Medium" """),
        ("user", "Key Points:\n{key_points}")
    ])
    
    # Chain execution
    chain1 = filter_prompt | llm
    result1 = chain1.invoke({"transcript": transcript})
    
    # Parse response
    import re
    json_match = re.search(r'\{.*\}', result1.content, re.DOTALL)
    if json_match:
        filtered_data = json.loads(json_match.group())
    else:
        filtered_data = {"key_points": ["Error parsing response"], "filtered_out": []}
    
    # Generate insights
    chain2 = insights_prompt | llm
    result2 = chain2.invoke({"key_points": "\n".join(filtered_data.get("key_points", []))})
    
    json_match2 = re.search(r'\{.*\}', result2.content, re.DOTALL)
    if json_match2:
        insights_data = json.loads(json_match2.group())
    else:
        insights_data = {"insights": []}
    
    return {
        "summary": filtered_data.get("key_points", []),
        "insights": insights_data.get("insights", []),
        "filtered_out": filtered_data.get("filtered_out", [])
    }

# Sample transcript
SAMPLE_TRANSCRIPT = """Advisor: Hi Mr. Sharma, how are you doing today?

Client: I'm good, thanks! Hey, I wanted to tell you - I just got a 50 lakh rupees bonus from my company last week.

Advisor: That's wonderful! Congratulations!

Client: Thanks! Also, I'm planning to buy a yacht next year. Been dreaming about sailing for a long time.

Advisor: That sounds exciting! How's the weather been in Mumbai?

Client: Pretty hot these days. Oh, and my daughter is starting her MBA in the US next month. So that's another big expense coming up.

Advisor: That's great news! Did you watch the IPL match yesterday?

Client: Yes! What a crazy game. Anyway, I should probably think about what to do with this bonus money. Also thinking about renovating my second home in Goa."""

# Main App
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>💼 Intelligent Wealth Advisory Assistant</h1>
        <p>Transform client conversations into actionable insights</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Instructions
    st.markdown("""
    <div class="info-box">
        <h4>📋 How to Use</h4>
        <ol>
            <li>Paste your conversation transcript below, or click "Load Sample" to see a demo</li>
            <li>Click "Analyze Transcript" to process the conversation</li>
            <li>Review the AI-generated summary, insights, and recommendations</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
    
    # Input section
    col1, col2 = st.columns([3, 1])
    with col1:
        st.subheader("📝 Conversation Transcript")
    with col2:
        if st.button("Load Sample", type="secondary"):
            st.session_state.transcript = SAMPLE_TRANSCRIPT
    
    transcript = st.text_area(
        "Paste transcript here:",
        value=st.session_state.get("transcript", ""),
        height=300,
        placeholder="Paste the conversation transcript here..."
    )
    
    # Analyze button
    if st.button("✨ Analyze Transcript", type="primary", use_container_width=True):
        if not transcript.strip():
            st.error("⚠️ Please enter or load a sample transcript first!")
        else:
            with st.spinner("🔄 Analyzing conversation..."):
                try:
                    results = analyze_transcript(transcript)
                    st.session_state.results = results
                    st.success("✅ Analysis complete!")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.info("💡 Make sure your OPENAI_API_KEY is set in the .env file")
    
    # Display results
    if "results" in st.session_state:
        results = st.session_state.results
        
        st.markdown("---")
        
        # Summary
        st.subheader("✅ Key Points Extracted")
        for i, point in enumerate(results["summary"], 1):
            st.markdown(f"""
            <div class="summary-box">
                <strong>{i}.</strong> {point}
            </div>
            """, unsafe_allow_html=True)
        
        # Insights
        st.subheader("📊 Actionable Insights & Recommendations")
        for insight in results["insights"]:
            priority_class = "priority-high" if insight.get("priority") == "High" else "priority-medium"
            st.markdown(f"""
            <div class="insight-box">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <h4 style="margin: 0;">{insight.get('category', 'N/A')}</h4>
                    <span class="{priority_class}">{insight.get('priority', 'Medium')} Priority</span>
                </div>
                <p><strong>Context:</strong> {insight.get('detail', 'N/A')}</p>
                <p><strong>Recommendation:</strong> {insight.get('recommendation', 'N/A')}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Filtered content
        if results["filtered_out"]:
            st.subheader("🗑️ Filtered Out (Irrelevant)")
            for item in results["filtered_out"]:
                st.markdown(f"• {item}")

if __name__ == "__main__":
    main()