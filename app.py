import streamlit as st
import time
import os
from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# --- 1. INITIAL SETUP & UI CONFIG ---
st.set_page_config(page_title="Enterprise AI Content Agent", layout="wide")
st.title("🚀 AI for Enterprise Content Operations")
st.markdown("Automating creation, compliance, and localization with Human-in-the-loop.")

# Sidebar for API Key and Settings
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Enter OpenAI API Key", type="password")
    target_lang = st.selectbox("Target Localization Language", ["Hindi", "Telugu", "Malayalam", "Bengali", "Punjabi", "Kannada", "Tamil", "Sanskrit"])
    st.divider()
    st.info("This prototype demonstrates multi-agent coordination and compliance guardrails.")

# Initialize Session State to track workflow progress
if "draft" not in st.session_state:
    st.session_state.draft = None
if "report" not in st.session_state:
    st.session_state.report = None
if "approved" not in st.session_state:
    st.session_state.approved = False

# --- 2. DEFINE AGENT LOGIC (LCEL) ---
def get_agents(api_key):
    model = ChatOpenAI(model="gpt-4-turbo", temperature=0, api_key=api_key)
    
    # Creator Agent
    creator_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an Enterprise Content Creator. Turn technical specs into engaging, professional blog posts."),
        ("human", "Generate a blog post based on these specs: {input}")
    ])
    
    # Compliance Agent (Structured Output)
    class ComplianceReport(BaseModel):
        status: str = Field(description="Either 'APPROVED' or 'REJECTED'")
        reasons: List[str] = Field(description="List of violations found")
        suggestions: Optional[str] = Field(description="How to fix the content")

    parser = JsonOutputParser(pydantic_object=ComplianceReport)
    compliance_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a Brand Governance Agent. Evaluate content against rules: 1. No competitors. 2. Professional tone. 3. No medical claims. \n{format_instructions}"),
        ("human", "Review this content: {content}")
    ]).partial(format_instructions=parser.get_format_instructions())
    
    # Localizer Agent
    localizer_prompt = ChatPromptTemplate.from_messages([
        ("system", "Translate the following text to {language} while maintaining tone."),
        ("human", "{content}")
    ])

    return (creator_prompt | model), (compliance_prompt | model | parser), (localizer_prompt | model)

# --- 3. MAIN UI LAYOUT ---
input_specs = st.text_area("Step 1: Enter Product Specs / Raw Data", 
                           placeholder="e.g., Our new 'CloudFlow' software automates data entry and is better than everything else.")

if st.button("Generate & Review Content"):
    if not api_key:
        st.error("Please enter your API Key in the sidebar.")
    else:
        creator, compliance, _ = get_agents(api_key)
        
        with st.spinner("Agent 1: Drafting content..."):
            st.session_state.draft = creator.invoke({"input": input_specs}).content
        
        with st.spinner("Agent 2: Running Compliance Audit..."):
            st.session_state.report = compliance.invoke({"content": st.session_state.draft})

# --- 4. DISPLAY RESULTS & HUMAN-IN-THE-LOOP ---
if st.session_state.draft:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Drafted Content")
        st.info(st.session_state.draft)
    
    with col2:
        st.subheader("Compliance Report")
        status = st.session_state.report['status']
        if status == "APPROVED":
            st.success("✅ STATUS: APPROVED")
        else:
            st.error("❌ STATUS: REJECTED")
            for reason in st.session_state.report['reasons']:
                st.write(f"- {reason}")
            st.warning(f"Suggestions: {st.session_state.report.get('suggestions', 'None')}")

    # HUMAN-IN-THE-LOOP SECTION
    if status == "APPROVED":
        st.divider()
        st.subheader("Step 2: Human Approval & Localization")
        st.write("The Compliance Agent approved the draft. Would you like to proceed with localization?")
        
        if st.button("Approve & Localize"):
            _, _, localizer = get_agents(api_key)
            with st.spinner(f"Agent 3: Translating to {target_lang}..."):
                final_text = localizer.invoke({"content": st.session_state.draft, "language": target_lang}).content
                st.success(f"Final {target_lang} Content:")
                st.write(final_text)
                st.balloons()