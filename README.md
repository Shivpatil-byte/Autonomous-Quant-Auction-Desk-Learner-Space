⚡ Autonomous Quant Auction Desk
An AI-powered, multi-agent trading desk designed to evaluate players, manage risk, and execute budget-optimized bids in real-time sports auctions.

📖 The Story: Why Do We Need This?
Picture this: It is auction day for the upcoming Ultimate Frisbee season. The captains of NightCrawlers and DiscPositive are sitting at the table, buzz and chaos filling the room. A star Handler goes up on the block. Human emotion takes over, a bidding war ensues, and a captain blows 60% of their total budget on a single player.

Ten minutes later, that same captain realizes they have no Cutters, no budget left, and the market is drying up.

Drafting a sports team is exactly like trading on the stock market. It requires cold math, risk management, and perfect memory of historical market trends. But humans get tired, biased, and emotional.

What if you had an algorithmic trading desk sitting next to you? What if an AI could instantly calculate a player's true mathematical value, check your current roster gaps, assess the scarcity of the remaining player pool, and tell you exactly what your maximum bid should be before you raise your paddle?

That is exactly what this project does. We turned a messy human draft into a highly disciplined, algorithmic trading floor.

🧠 What It Is (The Solution)
The Autonomous Quant Auction Desk is a local, AI-driven application built using LangGraph and Streamlit. It uses a three-agent cognitive architecture to evaluate players in real-time, backed by a Continuous Learning RAG (Retrieval-Augmented Generation) database that remembers past auctions.

Instead of guessing a player's worth, you feed the incoming player's stats into the desk, and three distinct AI agents go to work:

1️⃣ Agent 1: The Quant (Valuation & RAG)
This agent ignores the hype. It calculates a strict mathematical baseline using the player's goals, assists, and drops. Then, it queries a persistent FAISS Vector Database on your hard drive to look at historical market data. Did similar handlers sell for a premium last season? It adjusts the baseline price accordingly and explains its math.

2️⃣ Agent 2: The Risk Desk (Market & Portfolio Analysis)
This agent acts as your portfolio manager. It doesn't care how good the player is; it cares about your team's survival. It looks at:

Budget Health: Can we actually afford this?

Roster Composition: Do we already have too many Handlers? Do we desperately need Cutters?

Market Scarcity: How many average vs. elite players are left in the un-auctioned pool?
It flags the transaction as [SAFE], [WARNING], or [CRITICAL].

3️⃣ Agent 3: The Supervisor (Execution)
The final decision-maker. It reviews the Quant's valuation and the Risk Desk's warnings. Based on strict financial rules, it outputs a final BID or PASS decision, along with an absolute maximum ceiling price you are allowed to spend.

✨ Key High-Impact Features
Continuous Market Learning (RAG): The system starts with a "Cold Start." But every time a player is bought by any team, the transaction is embedded and saved permanently to your hard drive. By the 5th player, the AI is actively adjusting its prices based on the live inflation or deflation of the current market.

Dynamic Scarcity Tracking: The AI knows exactly who is left in the database. If there is only one Cutter left, the Risk Desk will recognize the scarcity and authorize a premium bid.

Hard Financial Guardrails: The UI and the LLM are strictly bound by the remaining budget. You mathematically cannot overspend.

Multi-Agent Debate: By separating the "Valuation" from the "Risk," the system mimics a real hedge fund, preventing the AI from hallucinating or falling in love with a star player it cannot afford.

🛠️ Tech Stack
Frontend: Streamlit (Dynamic state management and interactive UI)

Agentic Framework: LangGraph (State passing and multi-node routing)

LLM Engine: Groq (Llama-3.1-8b-instant for lightning-fast inference)

Vector Database: FAISS (Facebook AI Similarity Search)

Embeddings: HuggingFace (all-MiniLM-L6-v2)

🚀 How to Run the Project
Clone the Repository and navigate to the project folder.

Set up a Virtual Environment:

python -m venv myenv
# On Windows:
.\myenv\Scripts\activate
# On Mac/Linux:
source myenv/bin/activate

Install Dependencies:
pip install streamlit langchain-groq langgraph pydantic python-dotenv langchain-huggingface sentence-transformers faiss-cpu langchain-community

Set up your API Key:
Create a .env file in the root directory and add your Groq API key:
GROQ_API_KEY=your_api_key_here

Launch the Desk:
python -m streamlit run auction_rag.py