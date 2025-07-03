# New Function: Fetch Account Details for the Latest Billing Cycle
@app.get("/account-details-latest-billing-cycle/{account_name}")
async def account_details_latest_billing_cycle(account_name: str):
    """
    Fetch account details (total SIMs, total bill, and usage) for the last billing cycle.
    Args:
        account_name (str): The name of the account (e.g., 'Coca-Cola', 'BMW').
    Returns:
        dict: Contains total_sims, total_bill, total_usage_gb, and billing_cycle.
    """
    try:
        latest_cycle = get_latest_billing_cycle()
        query = """
            SELECT
                COUNT(DISTINCT sim_id) AS total_sims,
                CAST(SUM(total_bill) AS DECIMAL(10,2)) AS total_bill,
                CAST(SUM(total_usage) / 1024 AS DECIMAL(10,2)) AS total_usage_gb,
                billing_cycle
            FROM billing_data
            WHERE account_name = :account_name
            AND billing_cycle = :billing_cycle
            GROUP BY billing_cycle;
        """
        params = {"account_name": account_name, "billing_cycle": latest_cycle}

        data = fetch_data(query, params)
        if not data:
            logger.warning(f"No data found for account '{account_name}' in cycle {latest_cycle}")
            return {
                "total_sims": 0,
                "total_bill": 0.00,
                "total_usage_gb": 0.00,
                "billing_cycle": latest_cycle,
                "message": f"No data available for {account_name} in billing cycle {latest_cycle}"
            }

        result = data[0]  # Expecting one row since we're grouping by billing_cycle
        logger.info(f"Account details fetched for '{account_name}': {result}")
        return result
    except Exception as e:
        logger.error(f"Error fetching account details for '{account_name}': {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching account details: {str(e)}")