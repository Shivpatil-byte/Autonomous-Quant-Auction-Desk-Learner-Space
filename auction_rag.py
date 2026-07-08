import os
import json
import streamlit as st
from typing import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

# --- RAG IMPORTS ---
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

# ==========================================
# 1. DEFINE THE STATE & OUTPUT SCHEMAS
# ==========================================

class AuctionState(TypedDict):
    current_player_name: str
    current_player_stats: dict
    current_player_category: str
    team_budget_remaining: int
    current_roster_composition: dict
    remaining_pool_summary: dict
    agent1_predicted_value: int
    retrieved_comps: str       
    agent2_risk_flag: str
    final_decision: str
    max_bid_amount: int
    decision_reasoning: str

class ValuationOutput(BaseModel):
    reasoning: str = Field(description="Step-by-step math showing how you adjusted the baseline using the RAG market data.")
    predicted_value: int = Field(description="The final adjusted price in credits (integer only).")

class SupervisorOutput(BaseModel):
    decision: str = Field(description="Strictly output 'BID' or 'PASS'")
    max_bid: int = Field(description="The absolute maximum credits to bid (0 if PASS)")
    reasoning: str = Field(description="A concise explanation for the decision")

# Initialize the Groq Model
llm = ChatGroq(temperature=0.0, model_name="llama-3.1-8b-instant")

# ==========================================
# 2. DEFINE THE AGENT NODES
# ==========================================

def agent_1_valuation(state: AuctionState) -> dict:
    stats = state["current_player_stats"]
    category = state["current_player_category"]
    
    # --- PYTHON BASELINE STEP ---
    base_value = (stats.get("goals", 0) * 5) + (stats.get("assists", 0) * 4) - (stats.get("drops", 0) * 3)
    if base_value < 10: base_value = 10 

    # --- DYNAMIC RAG RETRIEVAL ---
    if st.session_state.has_historical_data:
        search_query = f"{category} with {stats.get('goals', 0)} goals, {stats.get('assists', 0)} assists, and {stats.get('drops', 0)} drops"
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 2})
        docs = retriever.invoke(search_query)
        comps_text = "\n".join([f"- {doc.page_content}" for doc in docs])
        
        rag_prompt_section = f"""HISTORICAL MARKET COMPARABLES (RAG Context):
{comps_text}

MANDATORY ADJUSTMENT RULE:
1. Compare this player's stats to the Historical Comparables.
2. Note the final sold prices of those comparables.
3. You MUST adjust the {base_value} baseline up or down to align with the historical market trend. 
4. DO NOT output the raw baseline if market data indicates a different trend."""

    else:
        comps_text = "No market history available yet. Cold Start Mode."
        rag_prompt_section = "No historical market data is available yet. You MUST rely STRICTLY on the raw mathematical baseline."

    # --- LLM SYNTHESIS STEP ---
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a quantitative sports analyst. 
        The raw mathematical baseline for this player is: {base_value} credits.
        
        {rag_prompt_section}
        
        CRITICAL INSTRUCTIONS: 
        Provide your step-by-step reasoning explaining how much premium or discount you are applying based on the RAG data.
        Then, provide the final adjusted predicted value as a clean integer.
        Rely strictly on the tool provided to submit your response. Do not manually format your text as JSON."""),
        ("human", "Category: {category}\nStats: {stats}\nBaseline Value: {base_value}")
    ])
    
    structured_llm = llm.with_structured_output(ValuationOutput)
    chain = prompt | structured_llm
    
    response = chain.invoke({
        "category": category,
        "stats": json.dumps(stats),
        "base_value": base_value,
        "rag_prompt_section": rag_prompt_section
    })
    
    return {
        "agent1_predicted_value": response.predicted_value,
        "retrieved_comps": comps_text 
    }

def agent_2_risk(state: AuctionState) -> dict:
    category = state["current_player_category"]
    roster = state["current_roster_composition"]
    budget = state["team_budget_remaining"]
    val = state["agent1_predicted_value"]
    
    is_affordable = "YES" if budget >= val else "NO"
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a roster risk manager evaluating a player acquisition.
        
        CRITICAL TEAM BUILDING RULES:
        1. Do NOT attempt to calculate math yourself. Rely strictly on the data provided by the user.
        
        Evaluate the risk of acquiring this player. Consider:
        - Current Roster Needs (Do we already have too many players in this category?).
        - Is the player affordable?
        - How scarce is this position in the remaining market?
        
        Output a short risk analysis paragraph starting with exactly one of these flags:
        [CRITICAL], [WARNING], or [SAFE]."""),
        ("human", """
        Player Category: {category}
        Valuation: {val}
        Our Budget: {budget} (Is Affordable based on valuation? {is_affordable})
        Our Roster: {roster}
        Remaining Pool: {pool}
        """)
    ])
    
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({
        "category": category,
        "val": val,
        "budget": budget,
        "is_affordable": is_affordable,
        "roster": json.dumps(roster),
        "pool": json.dumps(state["remaining_pool_summary"])
    })
    
    return {"agent2_risk_flag": response}

def agent_3_supervisor(state: AuctionState) -> dict:
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an automated risk supervisor. Determine the final BID or PASS decision and the maximum ceiling price.
        RULES:
        1. If Risk is [CRITICAL] or Current Budget is less than the Valuation, you MUST output PASS and max_bid = 0.
        2. If Risk is [WARNING], max_bid MUST be strictly LESS than the valuation.
        3. If Risk is [SAFE], max_bid can be slightly HIGHER than the valuation (up to a 20% premium).
        4. ABSOLUTE RULE: max_bid MUST NEVER exceed the Current Budget.
        5. DO NOT write mathematical equations or percentages in your reasoning. State the plain English reason.
        Return ONLY structured data."""),
        ("human", "Valuation: {valuation}\nRisk: {risk}\nCurrent Budget: {budget}")
    ])
    structured_llm = llm.with_structured_output(SupervisorOutput)
    chain = prompt | structured_llm
    response = chain.invoke({
        "valuation": state["agent1_predicted_value"],
        "risk": state["agent2_risk_flag"],
        "budget": state["team_budget_remaining"]
    })
    return {
        "final_decision": response.decision,
        "max_bid_amount": response.max_bid,
        "decision_reasoning": response.reasoning
    }

# ==========================================
# 3. BUILD THE LANGGRAPH
# ==========================================

workflow = StateGraph(AuctionState)
workflow.add_node("Valuation_Agent", agent_1_valuation)
workflow.add_node("Risk_Agent", agent_2_risk)
workflow.add_node("Supervisor", agent_3_supervisor)
workflow.set_entry_point("Valuation_Agent")
workflow.add_edge("Valuation_Agent", "Risk_Agent")
workflow.add_edge("Risk_Agent", "Supervisor")
workflow.add_edge("Supervisor", END)
app = workflow.compile()

# ==========================================
# 4. STREAMLIT FRONTEND UI
# ==========================================

st.set_page_config(page_title="Quant Auction Desk", layout="wide")

FAISS_INDEX_PATH = "auction_rag_db"

# --- PERSISTENT RAG DB INITIALIZATION ---
if "vectorstore" not in st.session_state:
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Check if a database already exists on the hard drive
    if os.path.exists(FAISS_INDEX_PATH):
        # allow_dangerous_deserialization=True is required by LangChain to load local pickle files safely
        st.session_state.vectorstore = FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
        st.session_state.has_historical_data = True
    else:
        # If no database exists, start fresh
        st.session_state.vectorstore = FAISS.from_texts(["[System Initialization Document - No Market Value]"], embeddings)
        st.session_state.has_historical_data = False

# Initialize standard Session State Variables
if "player_db" not in st.session_state:
    st.session_state.player_db = {}
if "roster_composition" not in st.session_state:
    st.session_state.roster_composition = {"handler": 0, "cutter": 0}
if "rostered_names" not in st.session_state:
    st.session_state.rostered_names = []
if "team_budget" not in st.session_state:
    st.session_state.team_budget = 600
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None

# --- UI Layout ---
st.title("⚡ Autonomous Quant Auction Desk (Persistent RAG)")
st.markdown("Agents evaluate players purely on math until market data is generated. Data is saved to your hard drive and loads automatically for the next auction.")

# Initial Setup Block
with st.expander("⚙️ 1. Initialize Player Database", expanded=(not st.session_state.player_db)):
    default_json = """{
    "Shiv (FrisBeast)": {"category": "handler", "stats": {"goals": 8, "assists": 38, "drops": 3}},
    "Malhar (Game of Throws)": {"category": "cutter", "stats": {"goals": 28, "assists": 6, "drops": 4}},
    "Tanay": {"category": "cutter", "stats": {"goals": 18, "assists": 5, "drops": 2}},
    "Tanya (FrisBeast)": {"category": "handler", "stats": {"goals": 12, "assists": 25, "drops": 5}},
    "Sanvi": {"category": "cutter", "stats": {"goals": 22, "assists": 10, "drops": 1}},
    "Pratham (Game of Throws)": {"category": "handler", "stats": {"goals": 4, "assists": 42, "drops": 6}},
    "Prince": {"category": "cutter", "stats": {"goals": 14, "assists": 3, "drops": 9}},
    "Lavanya": {"category": "handler", "stats": {"goals": 15, "assists": 20, "drops": 2}}
}"""
    json_input = st.text_area("Paste Player JSON Dictionary here:", value=default_json, height=150)
    
    if st.button("Load Players into Auction"):
        try:
            st.session_state.player_db = json.loads(json_input)
            st.success(f"Successfully loaded {len(st.session_state.player_db)} players!")
            st.session_state.last_analysis = None
        except json.JSONDecodeError:
            st.error("Invalid JSON format. Please check your syntax.")

st.divider()

# Sidebar: Portfolio Context
with st.sidebar:
    st.header("📊 Current Team Portfolio")
    budget_color = "normal" if st.session_state.team_budget > 100 else "inverse"
    st.metric(label="Budget Remaining", value=f"{st.session_state.team_budget} Credits", delta_color=budget_color)
    
    st.subheader("Roster Composition")
    for pos, count in st.session_state.roster_composition.items():
        st.text(f"{pos.title()}s: {count}")
    
    if st.session_state.rostered_names:
        st.subheader("Acquired Players")
        for name in st.session_state.rostered_names:
            st.markdown(f"- {name}")
            
    st.divider()
    st.write(f"🧠 **RAG DB (On Disk):** {'Loaded from Previous Auction' if st.session_state.has_historical_data else 'Empty / Cold Start'}")
    
    # Optional button to wipe the hard drive memory if you want to start a brand new season
    if st.button("🗑️ Wipe Historical RAG Database"):
        if os.path.exists(FAISS_INDEX_PATH):
            import shutil
            shutil.rmtree(FAISS_INDEX_PATH)
        st.session_state.vectorstore = FAISS.from_texts(["[System Initialization Document - No Market Value]"], embeddings)
        st.session_state.has_historical_data = False
        st.success("Database wiped! Refreshing...")
        st.rerun()

# Main Stage: Live Auction
st.subheader("🔍 Live Auction Block")

if st.session_state.player_db:
    player_options = [""] + list(st.session_state.player_db.keys())
    selected_player = st.selectbox("Select an incoming player to analyze:", player_options)

    if selected_player:
        player_data = st.session_state.player_db[selected_player]
        
        st.write(f"**Category:** {player_data['category'].title()}")
        st.json(player_data['stats'])
        
        if st.button("Run Multi-Agent Analysis"):
            with st.spinner("Querying RAG Memory & Analyzing Risk..."):
                
                remaining_handlers = sum(1 for p, data in st.session_state.player_db.items() if data['category'] == 'handler' and p != selected_player)
                remaining_cutters = sum(1 for p, data in st.session_state.player_db.items() if data['category'] == 'cutter' and p != selected_player)
                
                pool_summary = {
                    "handlers_left_in_auction": remaining_handlers,
                    "cutters_left_in_auction": remaining_cutters
                }
                
                initial_state = {
                    "current_player_name": selected_player,
                    "current_player_category": player_data["category"],
                    "current_player_stats": player_data["stats"],
                    "team_budget_remaining": st.session_state.team_budget,
                    "current_roster_composition": st.session_state.roster_composition,
                    "remaining_pool_summary": pool_summary
                }
                
                st.session_state.last_analysis = app.invoke(initial_state)
                
        # Display Analysis
        if st.session_state.last_analysis:
            final_state = st.session_state.last_analysis
            st.divider()
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📈 Agent 1: Quant Valuation (RAG)")
                st.info(f"Calculated Fair Value: **{final_state['agent1_predicted_value']} credits**")
                
                with st.expander("📚 View RAG Memory Used"):
                    st.write(final_state['retrieved_comps'])
                
                st.subheader("⚠️ Agent 2: Market Risk Desk")
                risk = final_state['agent2_risk_flag']
                if "[CRITICAL]" in risk: st.error(risk)
                elif "[WARNING]" in risk: st.warning(risk)
                else: st.success(risk)
            
            with col2:
                st.subheader("⚖️ Agent 3: Final Supervisor Action")
                if final_state['final_decision'] == "BID":
                    st.success(f"### ✅ APPROVED TO BID\n**Max Ceiling:** {final_state['max_bid_amount']} credits")
                else:
                    st.error(f"### 🛑 REJECTED (PASS)\n**Max Ceiling:** 0 credits")
                
                st.write("**Reasoning:**")
                st.write(f"*{final_state['decision_reasoning']}*")
        
        st.divider()
        st.subheader("🛒 Execute Auction Action")
        
        if st.session_state.team_budget <= 0:
            st.error("Out of Budget! You cannot buy any more players.")
            action_col1, action_col2 = st.columns(2)
            with action_col1:
                if st.button("❌ Mark as Sold to another team"):
                    del st.session_state.player_db[selected_player]
                    st.session_state.last_analysis = None
                    st.rerun()
            with action_col2:
                if st.button("🔄 Skip Player (Unsold)"):
                    st.session_state.last_analysis = None
                    st.rerun()
        else:
            action_col1, action_col2, action_col3 = st.columns(3)
            
            with action_col1:
                st.markdown("#### Acquired for our team?")
                purchase_price = st.number_input("Final Sold Price:", min_value=0, max_value=st.session_state.team_budget, value=0)
                
                if st.button("✅ Buy Player"):
                    # 1. Update Roster and Budget
                    st.session_state.team_budget -= purchase_price
                    cat = player_data["category"]
                    st.session_state.roster_composition[cat] = st.session_state.roster_composition.get(cat, 0) + 1
                    st.session_state.rostered_names.append(selected_player)
                    
                    # 2. **PERSISTENT LEARNING (SAVE TO DISK)**
                    g = player_data["stats"].get("goals", 0)
                    a = player_data["stats"].get("assists", 0)
                    d = player_data["stats"].get("drops", 0)
                    rag_entry = f"Historical Record: {cat.title()} with {g} goals, {a} assists, {d} drops -> Sold for {purchase_price} credits"
                    
                    st.session_state.vectorstore.add_texts([rag_entry])
                    st.session_state.vectorstore.save_local(FAISS_INDEX_PATH) # Physically writes the database to your folder
                    st.session_state.has_historical_data = True 
                    
                    # 3. Clean up
                    del st.session_state.player_db[selected_player]
                    st.session_state.last_analysis = None 
                    st.rerun()
                    
            with action_col2:
                st.markdown("#### Bought by another team?")
                other_team_price = st.number_input("Sold for (Credits):", min_value=0, value=0, key="other_price")
                
                if st.button("❌ Mark Sold elsewhere"):
                    # **PERSISTENT LEARNING (SAVE TO DISK)**
                    cat = player_data["category"]
                    g = player_data["stats"].get("goals", 0)
                    a = player_data["stats"].get("assists", 0)
                    d = player_data["stats"].get("drops", 0)
                    rag_entry = f"Historical Record: {cat.title()} with {g} goals, {a} assists, {d} drops -> Sold for {other_team_price} credits"
                    
                    st.session_state.vectorstore.add_texts([rag_entry])
                    st.session_state.vectorstore.save_local(FAISS_INDEX_PATH) # Physically writes the database to your folder
                    st.session_state.has_historical_data = True 
                    
                    del st.session_state.player_db[selected_player]
                    st.session_state.last_analysis = None
                    st.rerun()
                    
            with action_col3:
                st.markdown("#### Unsold / Skip?")
                st.write("Keep player in the database for later.")
                
                if st.button("🔄 Skip Player"):
                    st.session_state.last_analysis = None
                    st.rerun()

else:
    st.info("The player database is empty. Please initialize it using the expander above.")