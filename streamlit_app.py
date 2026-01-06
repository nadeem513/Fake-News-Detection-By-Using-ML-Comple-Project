import streamlit as st
import pandas as pd
import numpy as np
import re
import string
import pickle
import json
import os
import time
import random
from datetime import datetime
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
import plotly.express as px
import google.generativeai as genai
from deep_translator import GoogleTranslator
import feedparser
import math

# --- Configuration ---
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🚫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS Styling ---
st.markdown("""
<style>
    /* Global Theme */
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgb(15, 20, 35) 0%, rgb(5, 5, 15) 90%);
        color: #e0e0e0;
        font-family: 'Inter', sans-serif;
    }
    
    /* Hide Default Elements */
    header {visibility: hidden;}
    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}

    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 40px rgba(0, 210, 255, 0.1);
        border-color: rgba(0, 210, 255, 0.3);
    }

    /* Prediction Box */
    .prediction-box {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-weight: 800;
        text-transform: uppercase;
        margin: 20px 0;
        box-shadow: 0 0 20px rgba(0,0,0,0.3);
    }
    .fake-news {
        background: linear-gradient(135deg, rgba(255, 75, 75, 0.2), rgba(150, 0, 0, 0.2));
        border: 2px solid #ff4b4b;
        color: #ff4b4b;
        text-shadow: 0 0 10px rgba(255, 75, 75, 0.5);
    }
    .real-news {
        background: linear-gradient(135deg, rgba(46, 204, 113, 0.2), rgba(0, 100, 50, 0.2));
        border: 2px solid #2ecc71;
        color: #2ecc71;
        text-shadow: 0 0 10px rgba(46, 204, 113, 0.5);
    }
    .neutral-news {
        background: rgba(100, 100, 100, 0.2);
        border: 2px solid #aaa;
        color: #aaa;
    }

    /* Inputs */
    .stTextArea textarea, .stTextInput input {
        background-color: rgba(20, 25, 40, 0.8) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: #fff !important;
        border-radius: 10px;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #00d2ff !important;
        box-shadow: 0 0 10px rgba(0, 210, 255, 0.2) !important;
    }
    
    /* Buttons */
    .stButton button {
        background: linear-gradient(90deg, #00d2ff, #3a7bd5);
        color: white;
        border: none;
        border-radius: 30px;
        padding: 12px 30px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton button:hover {
        transform: scale(1.05);
        box-shadow: 0 0 20px rgba(0, 210, 255, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# --- Constants ---
TRUSTED_DOMAINS = [
    'bbc.com', 'reuters.com', 'apnews.com', 'npr.org', 'pbs.org', 'wsj.com', 
    'nytimes.com', 'washingtonpost.com', 'snopes.com', 'politifact.com', 
    'factcheck.org', 'dw.com', 'france24.com', 'bloomberg.com', 'aljazeera.com',
    'cnn.com', 'nbcnews.com', 'abcnews.go.com', 'cbsnews.com', 'theguardian.com'
]

SUSPICIOUS_DOMAINS = [
    'infowars.com', 'breitbart.com', 'rt.com', 'sputniknews.com', 'theonion.com', 
    'babylonbee.com', 'naturalnews.com', 'zerohedge.com', 'beforeitsnews.com',
    'worldtruth.tv', 'newspunch.com'
]

HOAX_KEYWORDS = [
    "leaked", "secret", "shocking", "miracle", "they don't want you to know", 
    "mind control", "aliens", "government plot", "faked", "cover up", 
    "illuminati", "new world order", "plandemic", "chip", "5g", 
    "bioweapon", "crisis actor", "deep state", "false flag"
]

# --- Helper Functions ---

def wordopt(text):
    text = text.lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub("\\W"," ",text) 
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', '', text)
    text = re.sub('\w*\d\w*', '', text)    
    return text

@st.cache_resource
def load_models():
    try:
        model = pickle.load(open('Best_Model_PAC.pkl', 'rb'))
        vectorizer = pickle.load(open('Vectorizer.pkl', 'rb'))
        return model, vectorizer
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

model, vectorizer = load_models()

def is_news_check(text, api_key=None):
    """Highly specialized news filter. Only allows news-style content."""
    text_clean = text.strip()
    
    # 1. Minimum Length Check
    if len(text_clean) < 15:
        return False, "This text is not news it only text"

    # 2. Strict Conversational Filter
    chat_patterns = [
         r'^(hello|hi|hey|how are you|how r u|good morning|good night|gm|gn|thanks|thank you|bye|goodbye)',
         r'^(tell me a joke|write a story|who are you|what is your name|can you help)',
         r'^(recipe|how to cook|ingredients|lyrics of)',
         r'^(what is the weather|what time is it|the time is)',
         r'^(i |my |we |you |he |she |it |they |the quick brown)', # Personal/Random starts
         r'^\s*([?!.]{1,})\s*$'
    ]
    
    if len(text_clean) < 100:
        if any(re.search(p, text_clean, re.IGNORECASE) for p in chat_patterns):
            return False, "This text is not news it only text"

    # 3. AI Filter (Smart Detection)
    if api_key:
        try:
            genai.configure(api_key=api_key)
            model_gen = genai.GenerativeModel('gemini-1.5-flash')
            prompt = f"""
            You are a strict News Filter. Determine if the text below is a NEWS ARTICLE/CLAIM or just RANDOM TEXT.
            
            Text: "{text[:200]}"
            
            Rules:
            - "NEWS": Must be a factual claim, event report, or public opinion piece.
            - "NOT_NEWS": Greetings, personal statements ("I like..."), questions ("What is..."), definitions, or random sentences ("The quick brown...").
            
            Return JSON: {{ "verdict": "NEWS" | "NOT_NEWS" }}
            """
            response = model_gen.generate_content(prompt)
            if "NOT_NEWS" in response.text.upper():
                 return False, "This text is not news it only text"
        except:
            pass # Fallback to lenient if AI fails
    
    return True, ""

def translate_to_english(text):
    try:
        translator = GoogleTranslator(source='auto', target='en')
        translation = translator.translate(text)
        was_translated = translation.strip().lower() != text.strip().lower()
        return translation, was_translated
    except:
        return text, False

def google_search(query, api_key, cse_id):
    if not api_key or not cse_id:
        return []
    try:
        url = "https://www.googleapis.com/customsearch/v1"
        params = {'q': query, 'key': api_key, 'cx': cse_id, 'num': 5}
        response = requests.get(url, params=params)
        if response.status_code == 200:
            return response.json().get('items', [])
    except:
        pass
    return []

def verify_with_search(query, api_key, cse_id, gemini_key):
    if not api_key or not cse_id:
        return None, None
    
    search_results = google_search(query, api_key, cse_id)
    if not search_results:
        return None, None
    
    if not gemini_key:
        return search_results, None
    
    try:
        genai.configure(api_key=gemini_key)
        model_gen = genai.GenerativeModel('gemini-1.5-flash')
        snippets = "\n".join([f"- Source: {r['displayLink']}\n  Snippet: {r['snippet']}" for r in search_results])
        
        prompt = f"""
        You are a Fact-Checking Judge. Compare the query with the Google Search results.
        Query: {query}
        Search Results: {snippets}
        
        1. Classify the query as: 
           - "REAL": Confirmed by multiple mainstream news sources (BBC, Reuters, AP, etc.) or checking sites.
           - "FAKE": Debunked by fact-checkers or lacks any credible source for a wild claim.
           - "UNCERTAIN": Ambiguous or no results.
        2. Provide a "Consistency Score" (0-100).
        3. Summarize consensus.
        
        Output JSON: {{ "status": "REAL"|"FAKE"|"UNCERTAIN", "score": 85, "summary": "...", "reputable_sources_found": [...] }}
        """
        response = model_gen.generate_content(prompt)
        json_match = re.search(r'\{.*\}', response.text, re.DOTALL)
        if json_match:
            return search_results, json.loads(json_match.group(0))
    except:
        pass
    
    return search_results, None

def generate_search_query(text, api_key=None):
    if not text: return ""
    if not api_key: return " ".join(text.split()[:12])
    try:
        genai.configure(api_key=api_key)
        model_gen = genai.GenerativeModel('gemini-1.5-flash')
        prompt = f"Extract the core verifiable claim/headline from this text (max 15 words). RETURN ONLY THE QUERY.\n\nText: {text[:500]}"
        response = model_gen.generate_content(prompt)
        return response.text.strip()
    except:
        return " ".join(text.split()[:12])

def analyze_content_quality(text, api_key=None):
    if not api_key: return None
    try:
        genai.configure(api_key=api_key)
        model_gen = genai.GenerativeModel('gemini-1.5-flash')
        prompt = f"""
        Analyze credibility based on writing style/logic.
        Text: "{text[:800]}"
        Classify as "REAL" (professional/neutral) or "FAKE" (propaganda/incoherent).
        Output JSON: {{ "label": "REAL"|"FAKE", "confidence": 0-100, "reason": "..." }}
        """
        response = model_gen.generate_content(prompt)
        json_match = re.search(r'\{.*\}', response.text, re.DOTALL)
        if json_match: return json.loads(json_match.group(0))
    except:
        pass
    return None

def get_sentiment_analysis(text, api_key=None):
    if api_key:
        try:
            genai.configure(api_key=api_key)
            model_gen = genai.GenerativeModel('gemini-1.5-flash')
            prompt = f"""
            Analyze sentiment/intensity.
            Text: {text[:500]}
            Output JSON: {{ "sentiment": "Positive"|"Neutral"|"Negative", "intensity": 0-100, "label": "Short label" }}
            """
            response = model_gen.generate_content(prompt)
            json_match = re.search(r'\{.*\}', response.text, re.DOTALL)
            if json_match: return json.loads(json_match.group(0))
        except:
            pass
    # Fallback
    return {"sentiment": "Neutral", "intensity": 50, "label": "Unknown"}

def evaluate_source(url):
    if not url: return "Unknown", "neutral", "N/A"
    try:
        domain = urlparse(url).netloc.lower()
        if domain.startswith("www."): domain = domain[4:]
        if any(td in domain for td in TRUSTED_DOMAINS): return "Trusted Source", "trusted", domain
        if any(sd in domain for sd in SUSPICIOUS_DOMAINS): return "Suspicious Source", "suspicious", domain
        return "Neutral/Unverified", "neutral", domain
    except:
        return "Invalid URL", "neutral", "N/A"

def generate_explanation(label, text, confidence, is_global, was_translated, source_type, api_key):
    if api_key:
        try:
            genai.configure(api_key=api_key)
            model_gen = genai.GenerativeModel('gemini-1.5-flash')
            prompt = f"Explain why this text is classified as {label} ({confidence}%). Context: Global Coverage={is_global}, Source={source_type}. Text: {text[:500]}"
            response = model_gen.generate_content(prompt)
            return response.text
        except: pass
    return f"This content was classified as {label} with {confidence:.1f}% confidence."

def detect_global(text):
    # Simplified placeholder
    return False

def scrape_url(url):
    try:
        response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            # Try to get article body
            paragraphs = soup.find_all('p')
            text = ' '.join([p.get_text() for p in paragraphs])
            headline = soup.find('h1').get_text() if soup.find('h1') else ""
            return headline, text
    except:
        pass
    return "", ""

def fetch_realtime_news():
    # Use generic RSS feeds
    rss_urls = [
         "http://feeds.bbci.co.uk/news/world/rss.xml",
         "https://www.reutersagency.com/feed/?best-topics=world&post_type=best",
    ]
    news_items = []
    for url in rss_urls:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:3]:
                news_items.append({
                    "title": entry.title,
                    "link": entry.link,
                    "description": entry.description,
                    "source": urlparse(entry.link).netloc
                })
        except: pass
    
    # --- Inject Fake News for Testing (Dynamic) ---
    fake_templates = [
        {"title": "ALIENS LAND IN CENTRAL PARK! Government Cover-up Revealed!", "desc": "Exclusive photos show alien spacecraft landing in New York. The President is hiding the truth."},
        {"title": "Scientists Confirm: Earth is Actually Flat and Resting on Turtles", "desc": "New studies from the Edge Foundation prove gravity is a lie. NASA has been faking photos for decades."},
        {"title": "BREAKING: Water Supply Contaminated with Mind-Control Serum!", "desc": "Whistleblower leaks documents showing fluoride is actually a government control agent."},
        {"title": "Celebrity Reveals: 'I Have Been a Hologram Since 2015'", "desc": "Shocking confession rocks Hollywood. Technology allows elite to live forever digitally."},
        {"title": "New Tax on Oxygen Proposed by United Nations", "desc": "Global elites want to charge you for breathing. Sign the petition now!"}
    ]
    
    # Pick 2 random fake stories to mix in
    injected_fakes = random.sample(fake_templates, 2)
    
    for fake in injected_fakes:
        news_items.append({
            "title": fake["title"],
            "link": "#",
            "description": fake["desc"],
            "source": "Simulation (Fake)"
        })
    
    # Shuffle to mix real and fake
    random.shuffle(news_items)
    
    return news_items

def save_feedback(data):
    if os.path.exists('history.json'):
         with open('history.json', 'r') as f: history = json.load(f)
    else: history = []
    history.append(data)
    with open('history.json', 'w') as f: json.dump(history, f)

# --- Main App ---

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2964/2964063.png", width=80)
    st.title("Fake News Detector")
    st.write("Advanced AI Verification System")
    
    gemini_key = st.secrets.get("GEMINI_API_KEY", "")
    google_api_key = st.secrets.get("GOOGLE_API_KEY", "")
    google_cse_id = st.secrets.get("GOOGLE_CSE_ID", "")
    
    st.divider()
    if gemini_key and google_api_key and google_cse_id:
        st.success("🔒 Backend Fully Configured")
    else:
        st.warning("⚠️ Backend Configuration Incomplete")

# Tabs
tab_verify, tab_feed, tab_history = st.tabs(["🔍 Verifier", "🌍 Global Feed", "📜 History"])

with tab_verify:
    st.markdown('<div class="glass-card"><h3>Search, Verify, Trust</h3></div>', unsafe_allow_html=True)
    
    input_type = st.radio("Input Source", ["Manual Text", "Article URL"], horizontal=True)
    
    news_input = ""
    news_headline = ""
    url_input = ""
    
    if input_type == "Manual Text":
        news_input = st.text_area("Paste article text here...", height=200)
    else:
        url_input = st.text_input("Enter Article URL...")
        if url_input:
            with st.spinner("Scraping content..."):
                h, t = scrape_url(url_input)
                if t:
                    news_input = t
                    news_headline = h
                    st.success("Content loaded!")
                else:
                    st.error("Could not scrape URL.")

    if st.button("VERIFY AUTHENTICITY"):
        if news_input:
            with st.spinner("Analyzing content..."):
                # 1. Strict textual check
                is_news, message = is_news_check(news_input, gemini_key)
                if not is_news:
                    st.markdown('<div class="glass-card"><div class="prediction-box" style="color: #aaa; border: 2px solid #aaa;">ONLY TEXT</div></div>', unsafe_allow_html=True)
                    st.warning("⚠️ " + message)
                    st.stop()

            # --- Preparation ---
            processed_text, was_translated = translate_to_english(news_input)
            
            # Pre-calculate sentiment for safety checks
            with st.spinner("Analyzing tone..."):
                sentiment_data = get_sentiment_analysis(processed_text, gemini_key)

            label = "Unknown"
            confidence = 0.0
            search_consistency = None
            search_results = []
            final_source_type = "neutral"
            ai_quality_analysis = None

            # --- 2. GLOBAL SEARCH VERIFICATION ---
            if google_api_key and google_cse_id:
                with st.spinner("🌍 Checking Global Sources..."):
                    if input_type == "Manual Text":
                         query_to_search = generate_search_query(news_input, gemini_key)
                    else:
                         query_to_search = news_headline if news_headline else (news_input[:100] if len(news_input) > 100 else news_input)
                    search_results, search_consistency = verify_with_search(query_to_search, google_api_key, google_cse_id, gemini_key)

            # --- 3. ML Processing ---
            cleaned = wordopt(processed_text)
            vec = vectorizer.transform([cleaned])
            prediction = model.predict(vec)
            
            try:
                if hasattr(model, 'predict_proba'):
                    probs = model.predict_proba(vec)
                    confidence = float(max(probs[0])) * 100
                elif hasattr(model, 'decision_function'):
                    df = model.decision_function(vec)
                    confidence = (1.0 / (1.0 + math.exp(-abs(float(df[0]))))) * 100
            except: confidence = 0.0
            
            # Default ML Label
            classes = list(model.classes_)
            if all(isinstance(c, str) for c in classes):
                ml_label = 'Fake News' if 'fake' in prediction[0].lower() else 'Real News'
            else:
                ml_label = 'Fake News' if prediction[0] == 0 else 'Real News'

            # --- 4. DECISION ENGINE ---
            decision_source = "AI Model"
            
            if search_consistency and isinstance(search_consistency, dict):
                search_status = search_consistency.get("status", "UNCERTAIN")
                
                if search_status == "REAL":
                    label = "Real News"
                    confidence = max(confidence, 98.0)
                    decision_source = "Global Search Verification"
                elif search_status == "FAKE":
                    label = "Fake News"
                    confidence = max(confidence, 98.0)
                    decision_source = "Global Search Debunking"
                else:
                    # Search Uncertain -> Try AI Content Analysis
                    ai_quality_analysis = analyze_content_quality(processed_text, gemini_key)
                    if ai_quality_analysis:
                        label = "Real News" if ai_quality_analysis['label'] == "REAL" else "Fake News"
                        confidence = ai_quality_analysis.get('confidence', confidence)
                        decision_source = "AI Content Analysis"
                    else:
                        # Fallback: Benefit of the Doubt (User-First Approach)
                        if input_type == "Manual Text":
                             intensity = sentiment_data.get('intensity', 0)
                             
                             # If Search is inconclusive, we assume Real News unless it's screamingly obvious.
                             # We IGNORE certain ML predictions that might be outdated.
                             
                             if intensity > 85 and "Alarmist" in sentiment_data.get('label', ''):
                                 label = "Fake News"
                                 confidence = 90.0
                                 decision_source = "Suspicious & Alarmist Tone"
                             else:
                                 # Default to Real for everything else (News usually is negative/intense)
                                 label = "Real News"
                                 confidence = 60.0
                                 decision_source = "Likely Real (Benefit of Doubt)"
                        else:
                             # For URLs, we trust the model more + Domain check later
                             label = ml_label

            else:
                # No search -> Try AI Content Analysis
                ai_quality_analysis = analyze_content_quality(processed_text, gemini_key)
                if ai_quality_analysis:
                    label = "Real News" if ai_quality_analysis['label'] == "REAL" else "Fake News"
                    confidence = ai_quality_analysis.get('confidence', confidence)
                    decision_source = "AI Content Analysis"
                else:
                            # Fallback: Smart Hybrid (ML + Sentiment)
                        # Combines ML's pattern recognition with Sentiment's tone analysis
                        # Fallback: Keyword & Tone Safety Net
                        if input_type == "Manual Text":
                             intensity = sentiment_data.get('intensity', 0)
                             sentiment = sentiment_data.get('sentiment', 'Neutral')
                             text_lower = processed_text.lower()
                             
                             # 1. Keyword Check (Specific Hoax Triggers)
                             if any(k in text_lower for k in HOAX_KEYWORDS):
                                 label = "Fake News"
                                 confidence = 95.0
                                 decision_source = "Suspicious Keywords Detected"
                             # 2. Extreme Intensity (Screaming/Alarmist)
                             elif intensity > 80:
                                 label = "Fake News"
                                 confidence = 85.0
                                 decision_source = "Suspicious & Alarmist Tone"
                             # 3. High Intensity + Negative (Likely Fearmongering)
                             elif intensity > 65 and sentiment == "Negative":
                                 label = "Fake News"
                                 confidence = 75.0
                                 decision_source = "Suspicious Negative Tone"
                             else:
                                 # Benefit of Doubt for everything else
                                 label = "Real News"
                                 confidence = 60.0
                                 decision_source = "Likely Real (Benefit of Doubt)"
                        else:
                             label = ml_label

            # Domain Override
            if input_type == "Article URL" and url_input:
                source_label, source_type, actual_source = evaluate_source(url_input)
                final_source_type = source_type
                if source_type == "trusted" and label == "Fake News":
                     label = "Real News"
                     decision_source = "Trusted Domain"
                elif source_type == "suspicious" and label == "Real News":
                     label = "Fake News"
                     decision_source = "Suspicious Domain"

            # --- Advanced Analysis ---
            with st.spinner("Finalizing analysis..."):
                is_global = detect_global(processed_text)
                explanation = generate_explanation(label, processed_text, confidence, is_global, was_translated, final_source_type, gemini_key)

            # --- Results Display ---
            st.markdown('<div class="glass-card" style="border: 2px solid rgba(0, 210, 255, 0.2);">', unsafe_allow_html=True)
            
            col_logo, col_text, col_metrics = st.columns([1, 2, 1])
            with col_logo:
                st.write("") # Logo placeholder or icon

            with col_text:
                css_class = "fake-news" if "Fake" in label else "real-news" if "Real" in label else "neutral-news"
                st.markdown(f'<div class="prediction-box {css_class}" style="font-size: 2.5rem; letter-spacing: 2px;">{label}</div>', unsafe_allow_html=True)
                if confidence:
                     st.progress(confidence / 100)
            
            with col_metrics:
                 st.metric("Confidence", f"{confidence:.1f}%")
                 st.caption(f"Source: {decision_source}")

            # --- Reporting & Sentiment UI ---
            st.divider()
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                st.markdown(f"#### 🎭 Sentiment: {sentiment_data['sentiment']}")
                st.progress(sentiment_data['intensity'] / 100)
                st.caption(f"Tone: {sentiment_data['label']}")
            
            with col_s2:
                report_text = f"""# FAKE NEWS VERIFICATION REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
--------------------------------------------------
INPUT TEXT: {processed_text[:200]}...
RESULT: {label.upper()}
CONFIDENCE: {confidence:.2f}%
SENTIMENT: {sentiment_data['sentiment']} ({sentiment_data['label']})
--------------------------------------------------
AI REASONING:
{explanation}
"""
                st.download_button(
                    label="📥 Download Report",
                    data=report_text,
                    file_name=f"verification_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                    mime="text/markdown"
                )

            # --- Search Consensus Display ---
            if search_consistency and isinstance(search_consistency, dict):
                 st.divider()
                 st.markdown("### 🌍 Global Verification Consensus")
                 s_score = search_consistency.get("score", 0)
                 st.progress(s_score / 100)
                 st.info(f"**AI Summary:** {search_consistency.get('summary', 'No summary available.')}")
                 sources = search_consistency.get("reputable_sources_found", [])
                 if sources: st.write(f"**Corroborated by:** {', '.join(sources)}")
            
            if ai_quality_analysis:
                st.divider()
                st.markdown("### 🧠 AI Content Analysis")
                st.write(f"**Reasoning:** {ai_quality_analysis.get('reason', 'N/A')}")

            st.divider()
            st.markdown(f"### 🤖 Detailed Analysis")
            st.write(explanation)
            
            # --- Feedback Section ---
            st.divider()
            st.markdown("#### 💬 Help us improve")
            col_feed1, col_feed2 = st.columns(2)
            with col_feed1:
                if st.button("CORRECT ✅"): st.toast("Thank you!")
            with col_feed2:
                with st.popover("Report Error ⚠️"):
                    st.write("Correct label?")
                    cl = st.radio("Label:", ["Real News", "Fake News"])
                    if st.button("Submit"):
                        save_feedback({"timestamp": str(datetime.now()), "text": news_input[:100], "predicted": label, "user_label": cl})
                        st.success("Saved!")

            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.warning("Please provide input.")

with tab_feed:
    st.markdown("### 🌍 Live Global News Pulse")
    
    # --- Live Map Visualization ---
    articles = fetch_realtime_news()
    if articles:
        locations = {
            "bbc.com": {"lat": 51.5, "lon": -0.1, "name": "London"},
            "reuters.com": {"lat": 51.5, "lon": -0.1, "name": "London"},
            "aljazeera.com": {"lat": 25.3, "lon": 51.5, "name": "Doha"},
            "dw.com": {"lat": 50.7, "lon": 7.1, "name": "Bonn"},
            "france24.com": {"lat": 48.8, "lon": 2.3, "name": "Paris"},
            "nhk.or.jp": {"lat": 35.7, "lon": 139.7, "name": "Tokyo"},
            "indiatimes.com": {"lat": 28.6, "lon": 77.2, "name": "Delhi"},
            "scmp.com": {"lat": 22.3, "lon": 114.2, "name": "Hong Kong"},
            "apnews.com": {"lat": 40.7, "lon": -74.0, "name": "New York"}
        }
        map_data = []
        for art in articles:
            source = art['source']
            for domain, coords in locations.items():
                if domain in source:
                    map_data.append({**coords, "title": art['title']})
                    break
        if map_data:
            df_map = pd.DataFrame(map_data)
            fig_map = px.scatter_geo(df_map, lat='lat', lon='lon', hover_name='title', 
                                    projection="orthographic", color_discrete_sequence=['#00d2ff'],
                                    title="Active News Hotspots")
            fig_map.update_geos(showcountries=True, countrycolor="rgba(255,255,255,0.2)", 
                                showocean=True, oceancolor="rgba(10,10,30,1)",
                                showland=True, landcolor="rgba(30,30,50,1)")
            fig_map.update_layout(margin={"r":0,"t":40,"l":0,"b":0}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_map, width='stretch')

    # --- News Cards ---
    st.markdown("### 🌍 Live Global News Feed")
    
    col_live, col_info = st.columns([1, 4])
    with col_live:
         if st.toggle("🔴 LIVE Updates", help="Auto-refresh every 30s"):
             time.sleep(30)
             st.rerun()
    with col_info:
         st.caption("Auto-refreshes verified sources & simulated items.")
    
    if articles:
        for article in articles:
             with st.container():
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                # Feed Logic: Real for RSS, Fake for Simulation
                if article.get('source') == "Simulation (Fake)":
                    f_label, f_color = "Fake News", "#ff4b4b"
                else:
                    f_label, f_color = "Real News", "#2ecc71"
                
                col_feed1, col_feed2 = st.columns([3, 1])
                with col_feed1:
                    st.markdown(f"#### [{article['title']}]({article['link']})")
                    st.write(f"*{article['source']}*")
                    st.write(article['description'][:200] + "...")
                with col_feed2:
                    st.markdown(f'<div style="color:{f_color}; font-weight:bold; border:2px solid {f_color}; padding:10px; border-radius:10px; text-align:center;">{f_label}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

with tab_history:
    st.markdown("### 📜 Recent Verifications")
    if os.path.exists('history.json'):
        try:
            with open('history.json', 'r') as f: history_s = json.load(f)
            df_hist = pd.DataFrame(history_s)
            
            # Metrics
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            with m1: st.metric("Total Checks", len(df_hist))
            with m2: st.metric("Real News Detected", len(df_hist[df_hist.get('predicted','').str.contains('Real', na=False)]))
            with m3: st.metric("Fake News Detected", len(df_hist[df_hist.get('predicted','').str.contains('Fake', na=False)]))
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.dataframe(df_hist, use_container_width=True)
        except: st.write("History empty or corrupted.")
