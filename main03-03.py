from dateutil.relativedelta import relativedelta
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import StreamingResponse, PlainTextResponse
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import pandas as pd
from openai import OpenAI
import re
import logging
import asyncio
import datetime
from textwrap import dedent
from typing import Optional, List

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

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
DB_URI = os.getenv("DATABASE_URL")
engine = create_engine(DB_URI)

# OpenAI Client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Pydantic Models
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    query: str
    history: List[Message] = []

class KnowledgeBaseRequest(BaseModel):
    query: str

class RatePlan(BaseModel):
    rate_plan: str
    bundle_allowance: int
    bundle_fee: float
    home_rate: float
    row_rate: float

class WholesalePlan(BaseModel):
    wholesale_plan_name: str
    allowance: int
    plan_type: str
    fee: float
    out_of_bundle_rate_home: float
    out_of_bundle_rate_roaming: float

# Utility Functions
def get_latest_billing_cycle():
    try:
        with engine.connect() as conn:
            query = "SELECT MAX(billing_cycle) AS latest_cycle FROM billing_data;"
            result = conn.execute(text(query)).scalar()
            logger.info(f"Latest billing cycle fetched: {result}")
            return result if result else '2025-01'
    except Exception as e:
        logger.error(f"Error fetching latest billing cycle: {str(e)}")
        return '2025-01'

def fetch_data(query: str, params=None):
    try:
        logger.info(f"Executing query: {query} with params: {params}")
        with engine.connect() as conn:
            result = pd.read_sql_query(text(query), conn, params=params)
            data = result.to_dict(orient="records")
            logger.info(f"Fetched data: {data}")
            return data if data else []
    except Exception as e:
        logger.error(f"Database error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
    finally:
        engine.dispose()

def fetch_paginated_data(query: str, params=None, export_all: bool = False):
    try:
        with engine.connect() as conn:
            if export_all:
                result = pd.read_sql_query(text(query), conn, params=params)
                data = result.to_dict(orient="records")
                total = len(data)
            else:
                result = pd.read_sql_query(text(query), conn, params=params)
                data = result.to_dict(orient="records")
                count_query = "SELECT COUNT(*) as total FROM (" + query.split("LIMIT")[0].split("OFFSET")[0] + ") subquery"
                total = conn.execute(text(count_query), params).scalar()
            logger.info(f"Fetched {len(data)} rows with total count: {total}")
            return {"data": data, "total": total}
    except Exception as e:
        logger.error(f"Error fetching paginated data: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
    finally:
        engine.dispose()

def execute_query(query: str, params=None):
    try:
        with engine.connect() as conn:
            query_lower = query.lower().strip()
            logger.info(f"Executing query: {query}")
            if query_lower.startswith("select"):
                result = pd.read_sql_query(text(query), conn, params=params)
                data = result.to_dict(orient="records")
                logger.info(f"Query result: {data}")
                return data if data else []
            elif query_lower.startswith("update") or query_lower.startswith("insert into"):
                with conn.begin():
                    result = conn.execute(text(query), params or {})
                    affected_rows = result.rowcount
                action = "updated" if query_lower.startswith("update") else "inserted"
                response_text = f"Success, {action} {affected_rows} row{'s' if affected_rows != 1 else ''}"
                logger.info(response_text)
                return response_text
            else:
                raise ValueError(f"Unsupported query type: {query[:50]}...")
    except Exception as e:
        logger.error(f"Database error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")

def classify_query_intent(query: str) -> str:
    prompt = dedent(f"""
    Determine the intent of the user's query based on the following categories:
    - **data**: Simple data retrieval (e.g., listing, showing, or getting specific records).
    - **modification**: Data changes (e.g., updating, inserting, or deleting records).
    - **analysis**: Complex analysis (e.g., forecasting, trend analysis, or aggregations over time).
    
    Respond with 'data', 'modification', or 'analysis' only, based on the primary intent.

    Examples:
    - "List the top 10 SIMs by charges." → data
    - "What is the trend in data usage over time?" → analysis
    - "Predict next month's total charges." → analysis
    - "How much data did SIM123 use last month?" → data
    - "Update the rate plan for SIM123 to 'Gold'" → modification
    - "Add a new SIM for Pepsi with rate plan 'Basic'" → modification
    - "Change bundle allowance to 1000 for Standard Plan" → modification
    - "Show total usage for BMW" → data
    - "Analyze billing trends for Vodafone UK" → analysis
    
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
        logger.info(f"Classified intent for query '{query}': {intent}")
        return intent if intent in ['data', 'analysis', 'modification'] else 'data'
    except Exception as e:
        logger.error(f"Error classifying query intent: {e}")
        return 'data'


def rewrite_subquery(sql_query: str) -> str:
    """
    Rewrite a SQL query to fix subquery cardinality issues by ensuring subqueries return one row.
    Focuses on expressions like ABS with subqueries, adding SUM or LIMIT 1 as needed.
    """
    try:
        pattern = r"ABS\((SELECT.*?FROM.*?)(?:\)|WHERE|GROUP BY|ORDER BY)"
        matches = re.finditer(pattern, sql_query, re.IGNORECASE)

        rewritten_query = sql_query
        for match in matches:
            subquery = match.group(1)
            if not ("SUM(" in subquery.upper() or "AVG(" in subquery.upper() or "LIMIT 1" in subquery.upper()):
                if "total_usage" in subquery.lower() or "total_bill" in subquery.lower():
                    rewritten_subquery = subquery.replace("SELECT", "SELECT SUM(", 1) + ")"
                else:
                    rewritten_subquery = subquery + " LIMIT 1"
                rewritten_query = rewritten_query.replace(subquery, rewritten_subquery)

        logger.info(f"Rewritten query for cardinality fix: {rewritten_query}")
        return rewritten_query
    except Exception as e:
        logger.error(f"Error rewriting subquery: {e}")
        return sql_query


def generate_sql_query(user_message: str, history: List[Message]) -> str:
    history_str = "\n".join(
        [f"{msg.role}: {msg.content}" for msg in history]) if history else "No previous conversation."
    intent = classify_query_intent(user_message)

    prompt = dedent(f"""
    You are an expert in PostgreSQL SQL generation.
    Given a user request and conversation history, generate a valid SQL query based on the database schema below.
    Return **only the SQL query** without explanations or markdown.

    **Query Types:**
    - **SELECT**: For data retrieval (e.g., "show me", "list", "get", "find").
    - **UPDATE**: For modifying data (e.g., "update", "change", "modify", "set").
    - **INSERT**: For adding data (e.g., "add", "insert", "create").

    **Rules:**
    - Use the conversation history to resolve vague references (e.g., "that SIM" → a specific sim_id, "same month" → a billing_cycle).
    - For "update" or "change" with "rate plan" and a sim_id, generate an UPDATE query for `account_info`.
    - Keep queries simple and relevant; only add LIMIT if specified (e.g., "top 10").
    - Standardize network names (e.g., "Voda" or "Vodafone" → "Vodafone UK"), case-insensitive.
    - Use 'YYYY-MM' format for billing_cycle (e.g., '2025-01' for January 2025).
    - **Prediction Handling:** If the query involves prediction (e.g., "predict next month's bill"), fetch historical data (e.g., last 6 months) from `billing_data` or relevant tables instead of querying future data. Use aggregation (e.g., SUM) and time-based filters (e.g., billing_cycle >= past 6 months).
    - **Subquery Handling:** If a subquery (e.g., selecting sim_id by account_name) might return multiple rows, use `IN` instead of `=` to avoid cardinality errors. Only use `=` if explicitly limited to one row (e.g., with LIMIT 1 or a unique constraint).
    - **Critical:** Ensure subqueries in expressions (e.g., subtraction) return exactly one row by:
      - Adding specific conditions (e.g., billing_cycle = '2025-01') from history or context.
      - Using aggregation (e.g., SUM, AVG) if multiple rows are possible.
      - Adding LIMIT 1 if only one row is intended but conditions are incomplete.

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
        billing_cycle VARCHAR(7)  # Format as YYYY-MM (e.g., '2025-01')
    )
    - `account_info` (
        account_name VARCHAR(255) NOT NULL,
        sim_id VARCHAR(50) NOT NULL,
        rate_plan VARCHAR(50) NOT NULL,
        billing_cycle VARCHAR(7)  # Format as YYYY-MM
    )
    - `rate_plan` (
        rate_plan VARCHAR(255),
        bundle_allowance INT,
        bundle_fee NUMERIC(10, 2),
        home_rate NUMERIC(10,2),
        row_rate NUMERIC(10,2)
    )
    - **Note:** `billing_data` and `account_info` may have multiple rows per sim_id or account_name (one per billing_cycle).

    **Examples:**
    - "Show total usage for BMW" → SELECT SUM(total_usage) FROM billing_data WHERE account_name = 'BMW';
    - "Update rate plan for SIM123 to Gold" → UPDATE account_info SET rate_plan = 'Gold' WHERE sim_id = 'SIM123';
    - "Predict next month's bill for Tesla" → SELECT billing_cycle, SUM(total_bill) AS total_bill FROM billing_data WHERE sim_id IN (SELECT sim_id FROM account_info WHERE account_name = 'Tesla') AND billing_cycle >= TO_CHAR(DATE_TRUNC('month', CURRENT_DATE - INTERVAL '6 months'), 'YYYY-MM') GROUP BY billing_cycle ORDER BY billing_cycle DESC;
    - "Add a SIM for Pepsi with rate plan Basic" → INSERT INTO account_info (account_name, sim_id, rate_plan, billing_cycle) VALUES ('Pepsi', 'SIM_NEW_' || CURRENT_TIMESTAMP::TEXT, 'Basic', TO_CHAR(CURRENT_DATE, 'YYYY-MM'));

    **Conversation History:**
    {history_str}

    **User Request:** "{user_message}"
    **Intent:** {intent}
    **Output:** (Only return the SQL query)
    """)
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        sql_query = response.choices[0].message.content.strip()
        sql_query = re.sub(r"^```sql|```$", "", sql_query).strip()
        valid_starts = ("select", "update", "insert into")
        if not any(sql_query.lower().startswith(start) for start in valid_starts):
            raise ValueError(
                "Generated query is not a valid SQL statement (must start with SELECT, UPDATE, or INSERT).")

        # Check for subquery issues and rewrite if necessary
        if "select" in sql_query.lower() and "(" in sql_query:
            if not ("sum(" in sql_query.lower() or "avg(" in sql_query.lower() or "limit 1" in sql_query.lower()):
                logging.warning(f"Potential cardinality issue in query: {sql_query}")
                if "abs(" in sql_query.lower():
                    sql_query = rewrite_subquery(sql_query)

        logging.info(f"Generated SQL Query: {sql_query}")
        return sql_query
    except Exception as e:
        logger.error(f"Error generating SQL query: {e}")
        raise HTTPException(status_code=500, detail="Error generating SQL query.")

def generate_analysis(query: str, data: list, history: List[Message]) -> str:
    if not data:
        return "No data available for analysis."
    data_str = "\n".join([", ".join([f"{k}: {v}" for k, v in d.items()]) for d in data])
    history_str = "\n".join([f"{msg.role}: {msg.content}" for msg in history]) if history else "No history."
    prompt = dedent(f"""
    Analyze: "{query}"
    Data: {data_str}
    History: {history_str}
    Provide a complete prediction or insight in 90-110 words, as concise as possible. Focus on a specific forecast or trend conclusion, avoiding lists of all data points unless critical. Use averages, trends, or key figures to summarize, ensuring the response is fully formed. Use £ for currency (pounds). Do not suggest further analysis.
    """)
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": "You are a data analyst."}, {"role": "user", "content": prompt}],
            max_tokens=150,  # Allows less words
            temperature=0.2  # Keeps response focused
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Error generating analysis: {e}")
        return f"Analysis error: {str(data)}"

async def stream_response(text: str):
    for word in text.split():
        yield word + " "
        await asyncio.sleep(0.03)

async def format_analysis_response(text: str):
    for line in text.split("\n"):
        yield line + "\n"
        await asyncio.sleep(0.03)

# API Endpoints
@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        intent = classify_query_intent(request.query)
        sql_query = generate_sql_query(request.query, request.history)
        data = execute_query(sql_query)

        if not data:
            logger.warning("No data found for query")
            return StreamingResponse(stream_response("No relevant data found."), media_type="text/plain")

        if intent == 'analysis':
            analysis = generate_analysis(request.query, data, request.history)
            return StreamingResponse(format_analysis_response(analysis), media_type="text/plain")

        if isinstance(data, str):
            return StreamingResponse(stream_response(data), media_type="text/plain")
        return data
    except Exception as e:
        logger.error(f"Error in /chat: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error.")

@app.get("/top10_sims_by_bill")
async def top10_sims_by_bill():
    try:
        latest_cycle = get_latest_billing_cycle()
        query = """
            SELECT account_name, sim_id, rate_plan, total_usage, total_bill, billing_cycle
            FROM billing_data
            WHERE billing_cycle = :cycle
            ORDER BY total_bill DESC
            LIMIT 10;
        """
        params = {"cycle": latest_cycle}
        data = fetch_data(query, params)
        if not data:
            logger.warning(f"No data found for top 10 SIMs by bill in cycle {latest_cycle}")
            return {"message": f"No data available for billing cycle {latest_cycle}"}
        return data
    except Exception as e:
        logger.error(f"Error in /top10_sims_by_bill: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching top 10 SIMs by bill: {str(e)}")

@app.get("/total-usage-per-plan")
async def total_usage_per_plan():
    try:
        latest_cycle = get_latest_billing_cycle()
        query = """
            SELECT bd.rate_plan, 
                   CAST(SUM(bd.total_usage) / 1024 AS DECIMAL(10,2)) AS total_usage_gb
            FROM billing_data bd
            WHERE bd.billing_cycle = :cycle
            GROUP BY bd.rate_plan
            ORDER BY SUM(bd.total_usage) DESC;
        """
        params = {"cycle": latest_cycle}
        data = fetch_data(query, params)
        if not data:
            logger.warning(f"No data found for total usage per plan in cycle {latest_cycle}")
            return {"message": f"No data available for billing cycle {latest_cycle}"}
        return data
    except Exception as e:
        logger.error(f"Error in /total-usage-per-plan: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching total usage per plan: {str(e)}")

@app.get("/top-accounts-by-bill")
async def top_accounts_by_bill():
    try:
        latest_cycle = get_latest_billing_cycle()
        query = """
            SELECT account_name, 
                   CAST(SUM(total_bill) AS DECIMAL(10,1)) AS total_bill_last_month
            FROM billing_data
            WHERE billing_cycle = :cycle
            GROUP BY account_name, billing_cycle
            ORDER BY SUM(total_bill) DESC
            LIMIT 10;
        """
        params = {"cycle": latest_cycle}
        data = fetch_data(query, params)
        if not data:
            logger.warning(f"No data found for top accounts by bill in cycle {latest_cycle}")
            return {"message": f"No data available for billing cycle {latest_cycle}"}
        return data
    except Exception as e:
        logger.error(f"Error in /top-accounts-by-bill: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching top accounts by bill: {str(e)}")

@app.get("/top-accounts-by-usage")
async def top_accounts_by_usage():
    try:
        latest_cycle = get_latest_billing_cycle()
        latest_date = datetime.datetime.strptime(latest_cycle, '%Y-%m')
        cycle_minus_1 = latest_cycle
        cycle_minus_2 = (latest_date - relativedelta(months=1)).strftime('%Y-%m')
        #cycle_minus_2 = (latest_date - datetime.timedelta(days=30)).strftime('%Y-%m')
        
        logger.info(f"Fetching top accounts by usage for cycles: {cycle_minus_1}, {cycle_minus_2}")
        
        query = """
            WITH top_accounts AS (
                SELECT account_name
                FROM billing_data
                WHERE billing_cycle = :cycle_minus_1
                GROUP BY account_name
                ORDER BY SUM(total_usage) DESC
                LIMIT 5
            )
            SELECT bd.account_name, 
                   bd.billing_cycle,
                   CAST(SUM(bd.total_usage) / 1024 AS DECIMAL(10,2)) AS total_usage_gb
            FROM billing_data bd
            JOIN top_accounts ta ON bd.account_name = ta.account_name
            WHERE bd.billing_cycle IN (:cycle_minus_1, :cycle_minus_2)
            GROUP BY bd.account_name, bd.billing_cycle
            ORDER BY bd.account_name, bd.billing_cycle DESC;
        """
        params = {"cycle_minus_1": cycle_minus_1, "cycle_minus_2": cycle_minus_2}
        data = fetch_data(query, params)
        if not data:
            logger.warning(f"No data found for top accounts by usage in cycles {cycle_minus_1}, {cycle_minus_2}")
            return {"message": f"No data available for billing cycles {cycle_minus_1} or {cycle_minus_2}"}
        return data
    except Exception as e:
        logger.error(f"Error in /top-accounts-by-usage: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching top accounts by usage: {str(e)}")

@app.get("/accounts-by-sim-count")
async def accounts_by_sim_count():
    try:
        query = """
            SELECT account_name, COUNT(DISTINCT sim_id) AS number_of_sims
            FROM billing_data
            GROUP BY account_name
            ORDER BY number_of_sims DESC;
        """
        data = fetch_data(query)
        if not data:
            logger.warning("No data found for accounts by SIM count")
            return {"message": "No accounts or SIMs found in the database"}
        return data
    except Exception as e:
        logger.error(f"Error in /accounts-by-sim-count: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching accounts by SIM count: {str(e)}")

@app.get("/top-charged-sims")
def top_charged_sims():
    query = """
        SELECT account_name, sim_id, rate_plan, total_usage, total_bill, billing_cycle
        FROM billing_data bd
        ORDER BY billing_cycle DESC, total_bill DESC
        LIMIT 10;
    """
    return fetch_data(query)

@app.get("/aggregate-usage")
def aggregate_usage():
    query = """
        SELECT network, CAST((SUM(data_usage) /1024) AS DECIMAL(10,2)) AS total_usage
        FROM cdr_data
        GROUP BY network
        ORDER BY total_usage DESC
        LIMIT 10;
    """
    return fetch_data(query)

# Top Rate Plan by Usage: Converts usage from KB to GB for better readability
@app.get("/total-usage-per-plan")
def total_usage_per_plan():
    query = """
        SELECT bd.rate_plan, CONCAT(CAST((SUM(bd.usage_from_plan) / 1024) AS DECIMAL(10,2)), ' GB') AS total_usage
        FROM billing_data bd
        WHERE bd.billing_cycle = TO_CHAR(DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month'), 'YYYY-MM')
        GROUP BY bd.rate_plan
        ORDER BY SUM(bd.usage_from_plan) DESC;
    """
    return fetch_data(query)

#-----PENDING----Billing summary needs to include Account name as well as additional column, and it should be the first column.
@app.get("/billing-summary")
def billing_summary():
    query = """
        SELECT ai.rate_plan, COUNT(DISTINCT ai.sim_id) AS num_sims, SUM(bd.total_bill) as total_bill
        FROM account_info ai
        JOIN billing_data bd ON ai.sim_id = bd.sim_id
        GROUP BY ai.rate_plan
        ORDER BY total_bill DESC;
    """
    return fetch_data(query)

@app.get("/billing-total")
def billing_total():
    query = "SELECT CONCAT('£ ', SUM(total_bill)) AS bill_total FROM billing_data;"
    return fetch_data(query)

@app.get("/sim-total")
def sim_total():
    query = "SELECT COUNT(DISTINCT sim_id) AS total_sims FROM billing_data"
    return fetch_data(query)

############################################################ New APIs ############################################################
# Top 3 Accounts by Usage: Shows top 3 accounts’ usage and SIM count for last month (hardcoded to '2025-01')
@app.get("/top-accounts-usage")
def top_accounts_usage():
    query = """
        SELECT account_name, CONCAT(CAST((SUM(total_usage) /1024) AS DECIMAL(10,2)), ' GB') AS total_usage, COUNT(sim_id) AS number_of_sims 
        FROM billing_data 
        WHERE billing_cycle = '2025-01' 
        GROUP BY account_name 
        ORDER BY total_usage DESC 
        LIMIT 3
    """
    return fetch_data(query)

# Top 3 Accounts by Bill: Shows top 3 accounts’ bill and SIM count for last month (hardcoded to '2025-01')
@app.get("/top-accounts-bill")
def top_accounts_bill():
    query = """
        SELECT account_name, CONCAT('£ ', SUM(total_bill)) AS total_bill, COUNT(sim_id) AS number_of_sims 
        FROM billing_data 
        WHERE billing_cycle = '2025-01' 
        GROUP BY account_name 
        ORDER BY total_bill DESC 
        LIMIT 3
    """
    return fetch_data(query)

############################################################ Widgets/Cards on Dashboard ############################################################
# 1st Card - Shows total CDRs for current month across all SIMs, and CDR count trend for last 6 months
@app.get("/cdr-records-history")
def cdr_records_history():
    query = """
    WITH Monthly_CDRs AS (
        SELECT 
            TO_CHAR(timestamp, 'Mon YYYY') AS month_year,
            COUNT(*) AS total_cdrs
        FROM cdr_data
        WHERE timestamp >= DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '5 months' 
        GROUP BY month_year 
        ORDER BY MIN(timestamp)
    )
    SELECT 
        (SELECT COUNT(*) 
         FROM cdr_data 
         WHERE DATE_TRUNC('month', timestamp) = DATE_TRUNC('month', CURRENT_DATE)) AS current_month_cdrs, 
        month_year AS month, 
        total_cdrs
    FROM Monthly_CDRs;
    """
    return fetch_data(query)

@app.get("/billing-history")
def billing_history():
    query = """
    WITH Monthly_Bills AS (
        SELECT 
            TO_CHAR(TO_DATE(billing_cycle, 'YYYY-MM'), 'Mon YYYY') AS month_year, 
            SUM(total_bill) AS total_bill
        FROM billing_data
        WHERE TO_DATE(billing_cycle, 'YYYY-MM') >= DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '6 months'
          AND TO_DATE(billing_cycle, 'YYYY-MM') < DATE_TRUNC('month', CURRENT_DATE)
        GROUP BY month_year
        ORDER BY MIN(TO_DATE(billing_cycle, 'YYYY-MM'))
    )
    SELECT month_year AS month, total_bill FROM Monthly_Bills;
    """
    return fetch_data(query)

@app.get("/sim-total-history")
def sim_total_history():
    query = """
    WITH Monthly_Sims AS (
        SELECT 
            TO_CHAR(timestamp, 'Mon YYYY') AS month_year,
            COUNT(DISTINCT sim_id) AS total_sims
        FROM cdr_data
        WHERE timestamp >= DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '5 months'
        GROUP BY month_year
        ORDER BY MIN(timestamp)
    )
    SELECT 
        (SELECT COUNT(DISTINCT sim_id) 
         FROM cdr_data 
         WHERE DATE_TRUNC('month', timestamp) = DATE_TRUNC('month', CURRENT_DATE)) AS current_month_sims, 
        month_year AS month, 
        total_sims
    FROM Monthly_Sims;
    """
    return fetch_data(query)

@app.get("/account-total-history")
def account_total_history():
    query = """
    WITH Monthly_Accounts AS (
        SELECT 
            TO_CHAR(TO_DATE(billing_cycle, 'YYYY-MM'), 'Mon YYYY') AS month_year,
            COUNT(DISTINCT account_name) AS total_accounts
        FROM billing_data
        WHERE TO_DATE(billing_cycle, 'YYYY-MM') >= DATE_TRUNC('month', CURRENT_DATE) - INTERVAL '5 months'
        GROUP BY month_year
        ORDER BY MIN(TO_DATE(billing_cycle, 'YYYY-MM'))
    )
    SELECT 
        month_year AS month,
        total_accounts
    FROM Monthly_Accounts;
    """
    return fetch_data(query)

# Bar chart on Dashboard: Shows top 10 accounts by last month's bill
@app.get("/top-accounts-by-bill")
def top_accounts_by_bill():
    query = """
        SELECT account_name, 
               CAST(SUM(total_bill) AS DECIMAL(10,1)) AS total_bill_last_month
        FROM billing_data
        WHERE billing_cycle = TO_CHAR(DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month'), 'YYYY-MM')
        GROUP BY account_name, billing_cycle
        ORDER BY SUM(total_bill) DESC
        LIMIT 10;
    """
    return fetch_data(query)

# Top 5 accounts by previous 2 months usage
@app.get("/top-accounts-by-usage")
def top_accounts_by_usage():
    query = """
        WITH top_accounts AS (
            SELECT account_name
            FROM billing_data
            WHERE billing_cycle = TO_CHAR(DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month'), 'YYYY-MM')
            GROUP BY account_name
            ORDER BY SUM(total_usage) DESC
            LIMIT 5
        )
        SELECT bd.account_name, 
               bd.billing_cycle,
               CAST(SUM(bd.total_usage) / 1024 AS DECIMAL(10,2)) AS total_usage_gb
        FROM billing_data bd
        JOIN top_accounts ta ON bd.account_name = ta.account_name
        WHERE bd.billing_cycle IN (
            TO_CHAR(DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month'), 'YYYY-MM'),
            TO_CHAR(DATE_TRUNC('month', CURRENT_DATE - INTERVAL '2 month'), 'YYYY-MM')
        )
        GROUP BY bd.account_name, bd.billing_cycle
        ORDER BY bd.account_name, bd.billing_cycle DESC;
    """
    return fetch_data(query)

@app.get("/accounts-by-sim-count")
def accounts_by_sim_count():
    query = """
        SELECT account_name, COUNT(DISTINCT sim_id) AS number_of_sims
        FROM billing_data
        GROUP BY account_name
        ORDER BY number_of_sims DESC;
    """
    return fetch_data(query)

# New Functions/APIs added on 18th Feb
@app.get("/get_rate_plan_details")
def get_rate_plan_details():
    query = """
        SELECT * FROM rate_plan;
    """
    return fetch_data(query)

@app.get("/top10_sims_by_usage")
def top10_sims_by_usage():
    query = """
        SELECT account_name, sim_id, rate_plan, SUM(total_usage) AS total_usage
        FROM billing_data
        WHERE billing_cycle = TO_CHAR(DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month'), 'YYYY-MM')
        GROUP BY account_name, sim_id, rate_plan
        ORDER BY total_usage DESC
        LIMIT 10;
    """
    return fetch_data(query)

@app.get("/top10_sims_by_bill")
def top10_sims_by_bill():
    query = """
        SELECT account_name, sim_id, rate_plan, total_bill, billing_cycle, SUM(total_usage) AS total_usage
        FROM billing_data
        WHERE billing_cycle = TO_CHAR(DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month'), 'YYYY-MM')
        GROUP BY account_name, sim_id, rate_plan, billing_cycle, total_bill
        ORDER BY total_bill DESC
        LIMIT 10;
    """
    return fetch_data(query)

# Updated get_account_info with pagination, search, and sorting
@app.get("/get_account_info")
async def get_account_info(
    page: int = 1,
    limit: int = 10,
    search: Optional[str] = None,
    search_field: Optional[str] = "account_name",
    filter_type: Optional[str] = "contains",
    sort_by: str = "sim_id",
    sort_order: str = "asc",
    export_all: bool = False
):
    try:
        valid_columns = ["account_name", "sim_id", "rate_plan", "billing_cycle"]
        sort_by = sort_by if sort_by in valid_columns else "sim_id"
        sort_order = sort_order.lower() if sort_order in ["asc", "desc"] else "asc"
        valid_search_fields = ["account_name", "sim_id"]
        search_field = search_field if search_field in valid_search_fields else "account_name"
        valid_filter_types = ["exact", "contains"]
        filter_type = filter_type if filter_type in valid_filter_types else "contains"

        latest_cycle = get_latest_billing_cycle()
        query = """
            SELECT account_name, sim_id, rate_plan, billing_cycle
            FROM account_info
            WHERE billing_cycle = :cycle
        """
        params = {"cycle": latest_cycle}

        if search and search.strip():
            search_term = search.lower() if filter_type == "exact" else f"%{search.lower()}%"
            query += f" AND LOWER({search_field}) {'=' if filter_type == 'exact' else 'LIKE'} :search"
            params["search"] = search_term

        query += f" ORDER BY {sort_by} {sort_order.upper()}"
        if not export_all:
            offset = (page - 1) * limit
            query += " LIMIT :limit OFFSET :offset"
            params["limit"] = limit
            params["offset"] = offset

        print(f"Query: {query}, Params: {params}")

        result = fetch_paginated_data(query, params, export_all)
        if not result["data"]:
            logger.warning(f"No data found for account info in cycle {latest_cycle}")
            return {"data": [], "total": 0, "message": f"No data available for billing cycle {latest_cycle}"}
        return result
    except Exception as e:
        logger.error(f"Error in get_account_info: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching account info: {str(e)}")

@app.get("/accounts_bill_past_six_months")
def accounts_bill_past_six_months():
    query = """
        SELECT billing_cycle, CAST(SUM(total_bill) AS DECIMAL(10,2)) AS total_bill
        FROM billing_data
        WHERE billing_cycle >= TO_CHAR(DATE_TRUNC('month', CURRENT_DATE - INTERVAL '6 months'), 'YYYY-MM')
        GROUP BY billing_cycle
        ORDER BY billing_cycle ASC
        LIMIT 6;
    """

    return fetch_data(query)

@app.get("/accounts_usage_past_six_months")
def accounts_usage_past_six_months():
    query = """
        SELECT billing_cycle, CAST(SUM(total_usage) / 1024 AS DECIMAL(10,2)) AS total_usage
        FROM billing_data
        WHERE billing_cycle >= TO_CHAR(DATE_TRUNC('month', CURRENT_DATE - INTERVAL '6 months'), 'YYYY-MM')
        GROUP BY billing_cycle
        ORDER BY billing_cycle ASC
        LIMIT 6;
    """
    return fetch_data(query)

@app.get("/rate_plan_usage_last_billing_cycle")
def rate_plan_usage_last_billing_cycle():
    query = """
        SELECT 
            bd.rate_plan, 
            CAST(SUM(bd.total_usage) / 1024 AS DECIMAL(10,2)) AS total_usage
        FROM billing_data bd
        WHERE bd.billing_cycle = (
            SELECT MAX(billing_cycle) FROM billing_data
        )
        GROUP BY bd.rate_plan
        ORDER BY bd.rate_plan;
    """
    return fetch_data(query)

@app.get("/health")
def health_check():
    logger.info("Health check requested")
    return {"status": "FastAPI server is running."}

CAPABILITY_SET = """
### Chatbot Capability Set

#### Overview
The Billing AI Chatbot interacts with billing and account data stored in a PostgreSQL database. It uses OpenAI's GPT-4o-mini for intent classification and SQL generation, integrated with a FastAPI backend.

#### Data Retrieval
- **Predefined Queries**: Supports specific queries mapped to API endpoints:
  - `top 10 sims by bill`: Retrieves top 10 SIMs by bill from the latest billing month.
  - `total bill`: Shows total bill across all SIMs with currency (£).
  - `billing summary`: Summarizes billing by rate plan (currently lacks account name - pending enhancement).
  - Full list includes: 
    - `top rate plan by usage`: Usage per rate plan in GB.
    - `top network by usage`: Aggregated usage by network in GB.
    - `total sims`: Counts unique SIMs.
    - `sim count per account`: SIMs per account.
    - `top accounts by usage/bill`: Top accounts by usage or bill for last month.
    - Trends: `account total trend`, `sim total trend`, `billing history`, `cdr records trend`.
    - `rate plan details`: Full rate plan information.
    - `top 10 sims by usage`: Top SIMs by usage for last month.
- **Dynamic Queries**: Generates SQL for custom retrieval using the database schema:
  - Example: "Show total usage for BMW" → `SELECT SUM(total_usage) FROM billing_data WHERE account_name = 'BMW';`.
  - Supports queries across `cdr_data`, `billing_data`, `account_info`, and `rate_plan` tables.

#### Data Modification
- **Updates**: Modifies existing records:
  - Example: "Update rate plan for SIM123 to Gold" → `UPDATE account_info SET rate_plan = 'Gold' WHERE sim_id = 'SIM123';`.
- **Inserts**: Adds new records:
  - Example: "Add a SIM for Pepsi with rate plan Basic" → `INSERT INTO account_info (account_name, sim_id, rate_plan, billing_cycle) VALUES ('Pepsi', 'SIM_NEW_' || CURRENT_TIMESTAMP::TEXT, 'Basic', TO_CHAR(CURRENT_DATE, 'YYYY-MM'));`.
- Returns success messages (e.g., "Success, updated 1 row").

#### Data Analysis
- Provides insights for complex queries:
  - Example: "Analyze billing trends for Vodafone UK" → Retrieves data and generates textual analysis.
- Uses conversation history for context-aware insights.

#### User Features
- **Speech Recognition**: Supports voice input via Web Speech API.
- **Chat History**: Persistable in sessionStorage, exportable as text with ASCII-formatted tables.
- **Suggested Questions**: Predefined buttons for quick queries (e.g., "Top 10 SIMs by bill").
- **Real-time Responses**: Streams non-table responses word-by-word.
- **New Chat**: Clears history with an option to export first.

#### Account Page Features
- **Table Display**: Paginated, sortable, searchable table of `account_info` for the last month.
- **Filtering**: Supports `exact` or `contains` on `account_name` and `sim_id`.
- **Sorting**: Available on all columns (`account_name`, `sim_id`, `rate_plan`, `billing_cycle`).
- **Row Selection**: Checkboxes for selecting rows.
- **CSV Export**: Options for current page or all records (up to 135,245 rows tested).
- **Actions**: Placeholder for changing rate plans (e.g., "Change Rate Plan" button).

#### Additional Features
- **Multi-language Support**: Planned as a future enhancement (not currently implemented).
- **Error Handling**: Returns user-friendly messages (e.g., "No data found") for empty results or errors.

#### Limitations
- **No Deletion**: Does not support deleting records (e.g., "Delete SIM123" is not implemented).
- **Scope**: Limited to billing/account data within the specified PostgreSQL schema; cannot handle unrelated tasks (e.g., stock predictions).
- **Billing Summary**: Missing account name column (pending enhancement).
- **Real-time Data**: Does not fetch real-time data beyond the database snapshot.

#### Future Enhancements
- Add multi-language query support.
- Implement deletion capabilities.
- Enhance billing summary with account names.
- Stream large exports (e.g., CSV) for performance with 135,245+ records.
"""

@app.post("/knowledge_base")
async def knowledge_base(request: KnowledgeBaseRequest):
    try:
        logger.info(f"Received query: {request.query}")
        history_str = "\n".join([f"{msg.role}: {msg.content}" for msg in getattr(request, 'history', [])]) if hasattr(request, 'history') else "No previous conversation."
        prompt = dedent(f"""
        You are an expert on the chatbot's capabilities. Answer the user's query based on the following documentation:
        
        {CAPABILITY_SET}
        
        Conversation history:
        {history_str}
        
        Query: "{request.query}"
        Provide a concise, accurate response based on the documentation above.
        """)
        logger.info("Sending request to OpenAI")
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=200
        )
        logger.info("Received response from OpenAI")
        text = response.choices[0].message.content.strip()
        return StreamingResponse(stream_response(text), media_type="text/plain")
    except Exception as e:
        logger.error(f"Error in knowledge_base: {e}")
        raise HTTPException(status_code=500, detail="Error processing knowledge base query")

@app.get("/knowledge-base-info")
async def get_knowledge_base_info():
    logger.info("Fetching static knowledge base info")
    return PlainTextResponse(CAPABILITY_SET)

@app.get("/get_rate_plans")
async def get_rate_plans(
    page: int = 1,
    limit: int = 10,
    search: str = "",
    search_field: str = "rate_plan",
    filter_type: str = "contains",
    sort_by: str = "rate_plan",
    sort_order: str = "asc"
):
    try:
        with engine.connect() as conn:
            query = "SELECT * FROM rate_plan WHERE 1=1"
            params = {}
            
            if search:
                if filter_type == "exact":
                    query += f" AND {search_field} = :search"
                else:
                    query += f" AND LOWER({search_field}) LIKE :search"
                    params["search"] = f"%{search.lower()}%"
            
            query += f" ORDER BY {sort_by} {sort_order}"
            query += " LIMIT :limit OFFSET :offset"
            params["limit"] = limit
            params["offset"] = (page - 1) * limit

            result = pd.read_sql_query(text(query), conn, params=params)
            data = result.to_dict(orient="records")

            count_query = "SELECT COUNT(*) as total FROM rate_plan WHERE 1=1"
            if search:
                if filter_type == "exact":
                    count_query += f" AND {search_field} = :search"
                else:
                    count_query += f" AND LOWER({search_field}) LIKE :search"
            total = conn.execute(text(count_query), params).scalar()

            return {"data": data, "total": total}
    except Exception as e:
        logger.error(f"Error fetching rate plans: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/create_rate_plan")
async def create_rate_plan(rate_plan: RatePlan):
    try:
        with engine.connect() as conn:
            with conn.begin():
                query = """
                    INSERT INTO rate_plan (rate_plan, bundle_allowance, bundle_fee, home_rate, row_rate)
                    VALUES (:rate_plan, :bundle_allowance, :bundle_fee, :home_rate, :row_rate)
                """
                conn.execute(text(query), {
                    "rate_plan": rate_plan.rate_plan,
                    "bundle_allowance": rate_plan.bundle_allowance,
                    "bundle_fee": rate_plan.bundle_fee,
                    "home_rate": rate_plan.home_rate,
                    "row_rate": rate_plan.row_rate,
                })
        return {"message": "Rate plan created successfully"}
    except Exception as e:
        logger.error(f"Error creating rate plan: {e}")
        raise HTTPException(status_code=500, detail=str(e))
from pydantic import BaseModel

class WholesalePlan(BaseModel):
    wholesale_plan_name: str
    allowance: int
    plan_type: str
    fee: float
    out_of_bundle_rate_home: float
    out_of_bundle_rate_roaming: float

@app.get("/get_wholesale_plans")
async def get_wholesale_plans(
    page: int = 1,
    limit: int = 10,
    search: str = "",
    search_field: str = "wholesale_plan_name",
    filter_type: str = "contains",
    sort_by: str = "wholesale_plan_name",
    sort_order: str = "asc"
):
    try:
        with engine.connect() as conn:
            query = "SELECT * FROM wholesale_plan WHERE 1=1"
            params = {}
            
            if search:
                if filter_type == "exact":
                    query += f" AND {search_field} = :search"
                else:
                    query += f" AND LOWER({search_field}) LIKE :search"
                    params["search"] = f"%{search.lower()}%"
            
            query += f" ORDER BY {sort_by} {sort_order}"
            query += " LIMIT :limit OFFSET :offset"
            params["limit"] = limit
            params["offset"] = (page - 1) * limit

            result = pd.read_sql_query(text(query), conn, params=params)
            data = result.to_dict(orient="records")

            count_query = "SELECT COUNT(*) as total FROM wholesale_plan WHERE 1=1"
            if search:
                if filter_type == "exact":
                    count_query += f" AND {search_field} = :search"
                else:
                    count_query += f" AND LOWER({search_field}) LIKE :search"
            total = conn.execute(text(count_query), params).scalar()

            return {"data": data, "total": total}
    except Exception as e:
        logger.error(f"Error fetching wholesale plans: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/create_wholesale_plan")
async def create_wholesale_plan(plan: WholesalePlan):
    try:
        with engine.connect() as conn:
            with conn.begin():
                query = """
                    INSERT INTO wholesale_plan (wholesale_plan_name, allowance, plan_type, fee, out_of_bundle_rate_home, out_of_bundle_rate_roaming)
                    VALUES (:wholesale_plan_name, :allowance, :plan_type, :fee, :out_of_bundle_rate_home, :out_of_bundle_rate_roaming)
                """
                conn.execute(text(query), {
                    "wholesale_plan_name": plan.wholesale_plan_name,
                    "allowance": plan.allowance,
                    "plan_type": plan.plan_type,
                    "fee": plan.fee,
                    "out_of_bundle_rate_home": plan.out_of_bundle_rate_home,
                    "out_of_bundle_rate_roaming": plan.out_of_bundle_rate_roaming,
                })
        return {"message": "Wholesale plan created successfully"}
    except Exception as e:
        logger.error(f"Error creating wholesale plan: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/get_sim_mapping")
async def get_sim_mapping(
        page: int = 1,
        limit: int = 10,
        search: str = "",
        search_field: str = "sim_id",
        filter_type: str = "contains",
        sort_by: str = "sim_id",
        sort_order: str = "asc"
):
    try:
        with engine.connect() as conn:
            query = """
                SELECT bd.account_name, bd.sim_id, bd.rate_plan as retail_plan, bd.total_usage, bd.billing_cycle, bd.wholesale_plan
                FROM billing_data bd
                WHERE 1=1
            """
            params = {}

            if search:
                if filter_type == "exact":
                    print(search)
                    query += f" AND {search_field} = :search"
                    params["search"] = search  # Handle exact match search value
                else:
                    query += f" AND LOWER({search_field}) LIKE :search"
                    params["search"] = f"%{search.lower()}%"  # Handle contains search value

            query += f" ORDER BY {sort_by} {sort_order}"
            query += " LIMIT :limit OFFSET :offset"
            params["limit"] = limit
            params["offset"] = (page - 1) * limit

            print(f"Query: {query}, Params: {params}")  # Debug print statement

            result = pd.read_sql_query(text(query), conn, params=params)
            data = result.to_dict(orient="records")

            count_query = "SELECT COUNT(*) as total FROM billing_data WHERE 1=1"
            if search:
                if filter_type == "exact":
                    count_query += f" AND {search_field} = :search"
                else:
                    count_query += f" AND LOWER({search_field}) LIKE :search"
            total = conn.execute(text(count_query), params).scalar()

            return {"data": data, "total": total}
    except Exception as e:
        logger.error(f"Error fetching SIM mapping: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/get_wholesale_analytics")
async def get_wholesale_analytics():
    """Fetch billing comparison for wholesale vs retail plans for the last 6 months."""
    try:
        with engine.connect() as conn:
            current_date = datetime.datetime.now()  # March 1, 2025
            billing_cycles = []
            for i in range(6):
                month = current_date - datetime.timedelta(days=30 * (i + 1))  # Offset by i+1 to get previous months
                billing_cycles.append(month.strftime('%Y-%m'))
            billing_cycles.sort()  # Ensure ascending order for consistency
            logger.info(f"Fetching wholesale analytics for cycles: {billing_cycles}")

            retail_query = """
                SELECT billing_cycle, SUM(total_bill) as total_retail_cost
                FROM billing_data
                WHERE billing_cycle IN :cycles
                GROUP BY billing_cycle
                ORDER BY billing_cycle DESC
            """
            retail_result = pd.read_sql_query(
                text(retail_query),
                conn,
                params={"cycles": tuple(billing_cycles)}
            )

            wholesale_query = """
                SELECT bd.billing_cycle, SUM(wp.fee + (bd.usage_out_of_bundle * wp.out_of_bundle_rate_home)) as total_wholesale_cost
                FROM billing_data bd
                JOIN wholesale_plan wp ON bd.wholesale_plan = wp.wholesale_plan_name
                WHERE bd.billing_cycle IN :cycles
                GROUP BY bd.billing_cycle
                ORDER BY billing_cycle DESC
            """
            wholesale_result = pd.read_sql_query(
                text(wholesale_query),
                conn,
                params={"cycles": tuple(billing_cycles)}
            )

            # Merge results and ensure all 6 months are represented
            data = pd.merge(
                retail_result,
                wholesale_result,
                on="billing_cycle",
                how="outer"
            ).fillna(0)

            result_dict = {
                "billing_cycles": billing_cycles[::-1],  # Reverse to descending order (latest first)
                "retail_costs": [0.0] * 6,
                "wholesale_costs": [0.0] * 6
            }
            for _, row in data.iterrows():
                if row["billing_cycle"] in billing_cycles:
                    idx = billing_cycles.index(row["billing_cycle"])
                    result_dict["retail_costs"][idx] = float(row["total_retail_cost"])
                    result_dict["wholesale_costs"][idx] = float(row["total_wholesale_cost"])

            logger.info(f"Returning wholesale analytics: {result_dict}")
            return result_dict
    except Exception as e:
        logger.error(f"Error fetching wholesale analytics: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting FastAPI server on 127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)