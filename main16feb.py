from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import pandas as pd
from openai import OpenAI
import re
import logging
import asyncio  # NEW: Import asyncio for handling async streaming
from textwrap import dedent
from fastapi.responses import StreamingResponse  # NEW: Import StreamingResponse for real-time responses

# Configure logging
logging.basicConfig(level=logging.INFO)

# Load environment variables
load_dotenv()

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database Connection
DB_URI = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/ai_module_db")
engine = create_engine(DB_URI)

# OpenAI API Client Initialization
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class ChatRequest(BaseModel):
    query: str
    
def classify_query_intent(query: str) -> str:
    """Classifies the user's query into 'data' or 'analysis' intent."""
    prompt = dedent(f"""
    Determine whether the user's query requires simple data retrieval or complex analysis (e.g., forecasting, trend analysis).
    Respond with 'data' or 'analysis' only.
    
    Examples:
    - "List the top 10 SIMs by charges." → data
    - "What is the trend in data usage over time?" → analysis
    - "Predict next month's total charges." → analysis
    - "How much data did SIM123 use last month?" → data
    
    Query: {query}
    Intent: 
    """)
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=10
        )
        intent = response.choices[0].message.content.strip().lower()
        print(intent)
        return intent if intent in ['data', 'analysis'] else 'data'
    except Exception as e:
        logging.error(f"Error classifying query intent: {e}")
        return 'data'

def generate_sql_query(user_message: str) -> str:
    """Generates a SQL query using OpenAI."""
    prompt = dedent(f"""
    You are an expert in PostgreSQL SQL generation.
    Given a user request, return a valid SQL query based on the database schema below.
    The query **must** only return the SQL itself without extra explanation.
    Add limits if suitable as per user request, infer the meaning correctly.
    Do not over complicate sql queries.
    Fix spelling of networks, and ignore case if needed.
    You are well versed with telecommunications Internet Service Providers and the queries will be around the same.
    Networks like Vodafone UK could be called Voda, Vodafone. Infer the meaning correctly.

    **Database Schema:**
    - `cdr_data` (
        sim_id VARCHAR(50) NOT NULL,
        data_usage INT,
        network VARCHAR(50),
        timestamp TIMESTAMP,
        country VARCHAR(50)
    )

    - `billing_data` (
        sim_id VARCHAR(50) NOT NULL,
	    account_name VARCHAR(255) NOT NULL,
        rate_plan VARCHAR(50),
    	bundle_allowance INT,
        total_usage INT,
        usage_from_plan INT,
        bundle_fee NUMERIC(10, 2),
        usage_out_of_bundle INT,
        charges_out_of_bundle NUMERIC(10, 2),
        total_bill NUMERIC(10, 2),
	    billing_cycle
    )
    
    - `account_info` (
        account_name VARCHAR(255) NOT NULL,
        sim_id VARCHAR(50) NOT NULL,
        rate_plan VARCHAR(50) NOT NULL,
	    billing_cycle  # Format as YYYY-MM
    )

    - `rate_plan` (
	rate_plan VARCHAR(255),
    bundle_allowance INT,
    bundle_fee NUMERIC(10, 2),
	out_of_bundle_rate_home NUMERIC(10,2),
	out_of_bundle_rate_row NUMERIC(10,2)
    )
    
    - **Note:** The combination of `sim_id`, `timestamp`, and `network` is unique in `cdr_data`.
    - accounts = ["Coca-Cola", "BMW", "Pepsi", "Mercedes", "Tesla"]
    - network = ["Vodafone UK", "Lebara", "TIM Brazil", "Swiss Telecom"]
    **User Request:** "{user_message}"
    **Output:** (Only return the SQL query)
    """)
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )
        sql_query = response.choices[0].message.content.strip()
        sql_query = re.sub(r"^```sql|```$", "", sql_query).strip()
        if not sql_query.lower().startswith("select"):
            raise ValueError("Generated query is not a valid SELECT statement.")
        logging.info(f"Generated SQL Query: {sql_query}")
        return sql_query
    except Exception as e:
        logging.error(f"Error generating SQL query: {e}")
        raise HTTPException(status_code=500, detail="Error generating SQL query.")

# Function to fetch data from database
def fetch_data(query, params=None):
    try:
        with engine.connect() as conn:
            result = pd.read_sql_query(text(query), conn, params=params)
            return result.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
    finally:
        engine.dispose()  # Ensure the connection is closed

def execute_query(query: str, params=None):
    """Executes an SQL query and returns results as a dictionary list."""
    try:
        with engine.connect() as conn:
            logging.info(f"Executing Query: {query}")
            result = pd.read_sql_query(text(query), conn, params=params)
            return result.to_dict(orient="records") or None
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")

def generate_analysis(query: str, data: list) -> str:
    """Generates a textual analysis of the data using OpenAI."""
    if not data:
        return "No data available for analysis."
    try:
        data_str = "\n".join([", ".join([f"{k}: {v}" for k, v in d.items()]) for d in data])
        prompt = dedent(f"""
        The user asked: "{query}"
        Here is the relevant data:
        {data_str}
        Analyze this data and provide insights. Include trends, forecasts, or comparisons.
        """)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": "You are a data analyst. Provide clear insights."},
                      {"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logging.error(f"Error generating analysis: {e}")
        return "Analysis unavailable. Here's the data: " + str(data)

# NEW: Streaming function
async def stream_response(text: str):
    """Yields the response word-by-word to simulate real-time streaming."""
    for word in text.split():
        yield word + " "
        await asyncio.sleep(0.03)  # Simulate delay for a typing effect

@app.post("/chat")
def chat(request: ChatRequest):
    """Handles chat requests with data retrieval or analysis."""
    try:
        intent = classify_query_intent(request.query)
        sql_query = generate_sql_query(request.query)
        data = execute_query(sql_query)
        
        if not data:
            print("no data found")
            return StreamingResponse(stream_response("No relevant data found."), media_type="text/plain")
        
        if intent == 'analysis':
            print(intent)
            # NEW: Stream analysis response dynamically
            analysis = generate_analysis(request.query, data)
            print(analysis)
            return StreamingResponse(stream_response(analysis), media_type="text/plain")
            # analysis = generate_analysis(request.query, data)
            # print(analysis)
            # return {"response": analysis}
        else:
            print(data)
            return {"response": data}
        
        # NEW: Stream analysis response dynamically
        analysis = generate_analysis(request.query, data)
        print(analysis)
        return StreamingResponse(stream_response(analysis), media_type="text/plain")

    except HTTPException as e:
        raise e
    except Exception as e:
        logging.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error.")

# Predefined API Endpoints (Directly fetch data from database)

# Top 10 SIMs by Bill: Change the logic to return top 10 SIMs from last billing month and show Account name, SIM ID, Rate Plan, Usage and Bill
@app.get("/top-charged-sims")
def top_charged_sims():
    query = """
        SELECT account_name, sim_id, rate_plan, total_usage, total_bill, billing_cycle
        FROM billing_data bd
		ORDER BY billing_cycle DESC , total_bill DESC-- Corrected column name
        LIMIT 10;
    """
    return fetch_data(query)

# Top Rate plan by usage: Change this to show the usage converted into latest unit like MB vs GB vs TB, conversion logic needs to be written down, values in DB are in KB.
@app.get("/aggregate-usage")
def aggregate_usage():
    query = """
        SELECT network, CAST((SUM(data_usage) /1024) /1024 AS DECIMAL(10,2)) AS total_usage
        FROM cdr_data
        GROUP BY network
        ORDER BY total_usage DESC
        LIMIT 10;
    """
    # SELECT network, CONCAT(CAST((SUM(data_usage) /1024) /1024 AS DECIMAL(10,2)), ' GB') AS total_usage
    return fetch_data(query)
    
# Top Rate plan by usage: Change this to show the usage converted into latest unit like MB vs GB vs TB, conversion logic needs to be written down, values in DB are in KB.
@app.get("/total-usage-per-plan")
def total_usage_per_plan():
    query = """
        SELECT ai.rate_plan, CONCAT(CAST((SUM(cd.data_usage) /1024) /1024 AS DECIMAL(10,2)), ' GB') AS total_usage
        FROM cdr_data cd
        JOIN account_info ai ON cd.sim_id = ai.sim_id
        GROUP BY ai.rate_plan
        ORDER BY total_usage DESC;
    """
    return fetch_data(query)

#Billing summary needs to include Account name as well as additional column, and it should be the first column.
@app.get("/billing-summary")
def billing_summary():
    query = """
        SELECT account_name, COUNT(DISTINCT sim_id) AS num_sims, CONCAT('£ ', SUM(total_bill)) AS total_bill, CONCAT(CAST((SUM(usage_out_of_bundle) /1024) /1024 AS DECIMAL(10,2)), ' GB') AS total_oob_usage
	    FROM billing_data 
        GROUP BY account_name
		ORDER BY total_bill DESC;
    """
     #SELECT ai.rate_plan, COUNT(DISTINCT ai.sim_id) AS num_sims, SUM(bd.total_bill) as total_bill  -- Corrected and improved
      #  FROM account_info ai
      #  JOIN billing_data bd ON ai.sim_id = bd.sim_id
      #  GROUP BY ai.rate_plan
      #  ORDER BY total_bill DESC;
    return fetch_data(query)

#Total Bill: Could we show the total bill with currency included and , formating as needed to show any amount in European format.
@app.get("/billing-total")
def billing_total():
    query = "SELECT CONCAT('£ ', SUM(total_bill)) AS bill_total FROM billing_data;"  # Simplified and corrected
    return fetch_data(query)

#Total SIM: Change the heading of the table to Total SIM.
@app.get("/sim-total")
def sim_total():
    query = "SELECT COUNT(DISTINCT sim_id) AS total_sims FROM billing_data"
    return fetch_data(query)
    
############################################################ New APIs ############################################################
#Top 3 Accounts by usage - show top 3 account, their usage, their SIMs for the last month.
# select account_name, CONCAT(CAST((SUM(total_usage) /1024) /1024 AS DECIMAL(10,2)), ' GB') AS total_usage, COUNT(sim_id) AS number_of_sims from billing_data WHERE billing_cycle = '2025-01' group by account_name ORDER BY total_usage DESC LIMIT 3
@app.get("/top-accounts-usage")
def top_accounts_usage():
    query = """
    WITH last_month AS (SELECT TO_CHAR(DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1 month', 'YYYY-MM') AS billing_month)
    	SELECT account_name, CONCAT(CAST((SUM(total_usage) /1024) /1024 AS DECIMAL(10,2)), ' GB') AS total_usage, COUNT(sim_id) AS number_of_sims 
    	FROM billing_data 
    	WHERE billing_cycle = (SELECT billing_month FROM last_month)
    	GROUP BY account_name 
    	ORDER BY total_usage DESC 
    	LIMIT 3;
	"""
    return fetch_data(query)
	
#Top 3 accounts by Bill - show top 3 accounts, their bill and total SIMs for last month.
# select account_name, CONCAT('£ ', SUM(total_bill)) AS total_bill, COUNT(sim_id) AS number_of_sims from billing_data WHERE billing_cycle = '2025-01' group by account_name ORDER BY total_bill DESC LIMIT 3
@app.get("/top-accounts-bill")
def top_accounts_bill():
    query = """
    WITH last_month AS (SELECT TO_CHAR(DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1 month', 'YYYY-MM') AS billing_month)
    	SELECT account_name, CONCAT('£ ', SUM(total_bill)) AS total_bill, COUNT(sim_id) AS number_of_sims 
    	FROM billing_data
    	WHERE billing_cycle = (SELECT billing_month FROM last_month)
    	GROUP BY account_name 
    	ORDER BY total_bill DESC 
    	LIMIT 3;
	"""
    return fetch_data(query)

############################################################ Parameterised APIs ############################################################
# Top X Network by usage: Change this to show the usage converted into latest unit like MB vs GB vs TB, conversion logic needs to be written down, values in DB are in KB.
# NEEDS CORRECTION
@app.get("/network-usage")
def network_usage():
    query = """
    WITH val1 AS (SELECT 5 AS limit_value) 
        SELECT network, CAST((SUM(data_usage) /1024) /1024 AS DECIMAL(10,2)) AS total_usage
        FROM cdr_data
        GROUP BY network
        ORDER BY total_usage DESC
        LIMIT (SELECT limit_value FROM val1);
    """
    # SELECT network, CONCAT(CAST((SUM(data_usage) /1024) /1024 AS DECIMAL(10,2)), ' GB') AS total_usage
    return fetch_data(query)

#2 - show top x SIMs per rate plan by usage - columns - Account, SIM, Rate plan, usage
@app.get("/topx-rateplan-oobusage")
def topx_rateplan_oobusage():
    query = """
	WITH val1 AS (SELECT 5 AS limit_value),
 	last_month AS (SELECT TO_CHAR(DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1 month', 'YYYY-MM') AS billing_month)
		SELECT DISTINCT ON (account_name) account_name, sim_id, rate_plan, usage_out_of_bundle || ' bytes' AS max_oob_usage
		FROM billing_data
		WHERE billing_cycle = (SELECT billing_month FROM last_month)
		ORDER BY account_name, usage_out_of_bundle DESC
		LIMIT (SELECT limit_value FROM val1);
    """
    return fetch_data(query)

#3 - show top x SIMs per rate plan by bill - Columns - Account, SIM, Rate plan, usage, bill
@app.get("/topx-rateplan-bill")
def topx_rateplan_bill():
    query = """
	WITH val1 AS (SELECT 5 AS limit_value),
 	last_month AS (SELECT TO_CHAR(DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1 month', 'YYYY-MM') AS billing_month)
		SELECT DISTINCT ON (account_name) account_name, sim_id, rate_plan, charges_out_of_bundle AS max_oob_bill
		FROM billing_data
		WHERE billing_cycle = (SELECT billing_month FROM last_month)
		ORDER BY account_name, charges_out_of_bundle DESC
		LIMIT (SELECT limit_value FROM val1);
    """
    return fetch_data(query)
#6 - show top x SIMs per Account by bill - Columns - Account, SIM, usage, Bill for the last month.
@app.get("/topx-sims-bill")
def topx_sims_bill():
    query = """
	WITH val1 AS (SELECT 5 AS limit_value),	
	last_month AS (SELECT TO_CHAR(DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1 month', 'YYYY-MM') AS billing_month)
		SELECT DISTINCT ON (account_name) account_name, sim_id, total_bill
		FROM billing_data
		WHERE billing_cycle = (SELECT billing_month FROM last_month)
		ORDER BY account_name, total_bill DESC
		LIMIT (SELECT limit_value FROM val1);
    """
    return fetch_data(query)
    
#7 - show top x SIMs per Account by usage - Columns - Account, SIM, usage for the last month.
@app.get("/topx-sims-usage")
def topx_sims_usage():
    query = """
	WITH val1 AS (SELECT 5 AS limit_value),
 	last_month AS (SELECT TO_CHAR(DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1 month', 'YYYY-MM') AS billing_month)
		SELECT DISTINCT ON (account_name) account_name, sim_id, total_usage
		FROM billing_data
		WHERE billing_cycle = (SELECT billing_month FROM last_month)
		ORDER BY account_name, total_usage DESC
		LIMIT (SELECT limit_value FROM val1);
    """
    
    #WITH val1 AS (SELECT 5 AS limit_value),
	#last_month AS (SELECT TO_CHAR(DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1 month', 'YYYY-MM') AS billing_month)
	#	SELECT account_name, CONCAT(MAX(total_usage), ' bytes') AS max_usage
	#	FROM billing_data 
	#	WHERE billing_cycle = (SELECT billing_month FROM last_month)
	#	GROUP BY account_name 
	#	ORDER BY max_usage
	#	LIMIT (SELECT limit_value FROM val1);
    return fetch_data(query)
    
#8 - Top X Accounts by usage - show top X account, their usage, their SIMs for the last month.
# select account_name, CONCAT(CAST((SUM(total_usage) /1024) /1024 AS DECIMAL(10,2)), ' GB') AS total_usage, COUNT(sim_id) AS number_of_sims from billing_data WHERE billing_cycle = '2025-01' group by account_name ORDER BY total_usage DESC LIMIT 3
@app.get("/topx-accounts-usage")
def topx_accounts_usage():
    query = """
	WITH val1 AS (SELECT 5 AS limit_value),
	last_month AS (SELECT TO_CHAR(DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1 month', 'YYYY-MM') AS billing_month)
	SELECT account_name, 
       CONCAT(CAST((SUM(total_usage) / 1024) / 1024 AS DECIMAL(10,2)), ' GB') AS total_usage, 
       COUNT(sim_id) AS number_of_sims 
	FROM billing_data 
	WHERE billing_cycle = (SELECT billing_month FROM last_month)
	GROUP BY account_name 
	ORDER BY total_usage DESC 
	LIMIT (SELECT limit_value FROM val1);
    """
    return fetch_data(query)
    
#9 - Top X accounts by Bill - show top X accounts, their bill and total SIMs for last month.
@app.get("/topx-accounts-bill")
def topx_accounts_bill():
    query = """
    WITH val1 AS (SELECT 5 AS limit_value), 
    	last_month AS (SELECT TO_CHAR(DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '1 month', 'YYYY-MM') AS billing_month)
    	SELECT account_name, CONCAT('£ ', SUM(total_bill)) AS total_bill, COUNT(sim_id) AS number_of_sims 
    	FROM billing_data
    	WHERE billing_cycle = (SELECT billing_month FROM last_month)
    	GROUP BY account_name 
    	ORDER BY total_bill DESC 
    	LIMIT (SELECT limit_value FROM val1);
	"""
	# WHERE billing_cycle = DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month') 

    return fetch_data(query)

############################################################ Widgets/Cards on Dashboard ############################################################
# 1st Card - show total CDRs for current month across all SIMs, and show the CDRs count trend for last 6 months
@app.get("/cdr-records-history")
def sim_total():
    query = """
    WITH Monthly_CDRs AS (
    SELECT 
        TO_CHAR(timestamp, 'Mon YYYY') AS month_year,  -- Converts to "Feb 2024" format
        COUNT(*) AS total_cdrs
    FROM cdr_data
    WHERE timestamp >= DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '5 months'
    GROUP BY month_year
    ORDER BY MIN(timestamp)  -- Ensures correct chronological order
)
SELECT 
    (SELECT COUNT(*) 
     FROM cdr_data 
     WHERE DATE_TRUNC('month', timestamp) = DATE_TRUNC('month', CURRENT_DATE)) AS current_month_cdrs,
    month_year AS month,  -- Renaming column for clarity
    total_cdrs
FROM Monthly_CDRs;
    """
    return fetch_data(query)
	
@app.get("/health")
def health_check():
    return {"status": "FastAPI server is running."}

# Run FastAPI server (For local development)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)