from sqlalchemy import create_engine, text
import pandas as pd
import random
import datetime
import time
from collections import defaultdict
import logging
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import SQLAlchemyError
import sys

# Configure logging without emoji characters for Windows compatibility
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("mock_data_generation.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# PostgreSQL connection for local database
DB_URI = "postgresql://postgres:manu9402*#@localhost:5433/ai_module_db"

try:
    engine = create_engine(DB_URI, echo=False, pool_pre_ping=True)
    # Test connection
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    logger.info("Database connection established successfully!")
except Exception as e:
    logger.error(f"Failed to connect to database: {e}")
    sys.exit(1)

# Define rate plan limits in MB for different data bundles
rate_plans = {
    "5GB Internet": 5120,
    "10GB Internet": 10240,
    "20GB Internet": 20480,
    "50GB Internet": 51200,
    "100GB Internet": 102400,
    "200GB Internet": 204800,
    "500GB Internet": 512000,
}

# Define bundle fees in currency units for each rate plan
bundle_fees = {
    "5GB Internet": 5,
    "10GB Internet": 10,
    "20GB Internet": 15,
    "50GB Internet": 25,
    "100GB Internet": 30,
    "200GB Internet": 50,
    "500GB Internet": 60,
}

# Define wholesale plans with allowance, type, fee, and out-of-bundle rates
wholesale_plans = {
    "Pool Plan A": {
        "allowance": 1000,
        "plan_type": "pool",
        "fee": 2.00,
        "oob_rate_home": 0.05,
        "oob_rate_roaming": 0.10,
    },
    "SIM Only B": {
        "allowance": 2000,
        "plan_type": "individual",
        "fee": 3.00,
        "oob_rate_home": 0.07,
        "oob_rate_roaming": 0.12,
    },
    "Pool Plan C": {
        "allowance": 5000,
        "plan_type": "pool",
        "fee": 5.00,
        "oob_rate_home": 0.06,
        "oob_rate_roaming": 0.11,
    },
}

# Lists of networks, countries, and accounts for mock data generation
networks = [
    "Lebara",
    "Vodafone UK",
    "3UK",
    "EE",
    "Swiss Telecom",
    "W3",
    "CKH Austria",
    "US Cellular",
    "Orange",
    "T-Mobile",
]

countries = [
    "USA",
    "UK",
    "Canada",
    "India",
    "Australia",
    "Brazil",
    "Italy",
    "Turkey",
    "Slovakia",
    "Germany",
    "France",
    "Spain",
    "Netherlands",
]

accounts = [
    "Coca-Cola",
    "BMW",
    "Pepsi",
    "Mercedes",
    "Tesla",
    "Ford",
    "Fiat",
    "Land Rover",
    "Skoda",
    "British Gas",
    "ItalGas",
    "Zomato",
    "Uber",
    "Ola",
    "Tesco",
    "Sainsbury",
    "Waitrose",
    "Lidl",
    "Coop",
    "Southern Electric",
    "Octopus",
    "Vodafone Broadband",
    "Sky",
    "Lebara",
    "DigiTalk",
    "TalkMobile",
    "Amazon",
    "Starbucks",
    "Microsoft",
    "Google",
    "Apple",
    "Samsung",
    "Netflix",
    "Spotify",
]

home_country = "UK"
home_rate = 0.015
row_rate_edited = 0.09876

# Get the current year and month for billing cycle calculations
current_year = datetime.datetime.now().year
current_month = datetime.datetime.now().month


def create_tables():
    """Drop and create necessary tables with correct PostgreSQL syntax."""
    try:
        with engine.connect() as conn:
            logger.info("Starting table creation process...")

            # Drop existing tables in correct order (respecting foreign key constraints)
            tables_to_drop = [
                "performance_analytics",
                "dashboard_metrics",
                "cdr_data",
                "billing_data",
                "account_info",
                "rate_plan",
                "wholesale_plan",
            ]

            for table in tables_to_drop:
                try:
                    conn.execute(text(f"DROP TABLE IF EXISTS {table} CASCADE"))
                    logger.info(f"Dropped table {table}")
                except Exception as e:
                    logger.warning(f"Failed to drop table {table}: {e}")

            # Create wholesale_plan table first (referenced by others)
            conn.execute(
                text(
                    """
                CREATE TABLE wholesale_plan (
                    wholesale_plan_name VARCHAR(255) PRIMARY KEY,
                    allowance INT NOT NULL DEFAULT 0,
                    plan_type VARCHAR(50) NOT NULL DEFAULT 'individual',
                    fee DECIMAL(10, 2) NOT NULL DEFAULT 0.00,
                    out_of_bundle_rate_home DECIMAL(10, 4) NOT NULL DEFAULT 0.0000,
                    out_of_bundle_rate_roaming DECIMAL(10, 4) NOT NULL DEFAULT 0.0000,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """
                )
            )
            logger.info("Created wholesale_plan table")

            # Create rate_plan table
            conn.execute(
                text(
                    """
                CREATE TABLE rate_plan (
                    rate_plan VARCHAR(255) PRIMARY KEY,
                    bundle_allowance INT NOT NULL DEFAULT 0,
                    bundle_fee DECIMAL(10, 2) NOT NULL DEFAULT 0.00,
                    home_rate DECIMAL(10, 4) NOT NULL DEFAULT 0.0000,
                    row_rate DECIMAL(10, 4) NOT NULL DEFAULT 0.0000,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """
                )
            )
            logger.info("Created rate_plan table")

            # Create cdr_data table (without inline INDEX - PostgreSQL doesn't support this)
            conn.execute(
                text(
                    """
                CREATE TABLE cdr_data (
                    id SERIAL PRIMARY KEY,
                    sim_id VARCHAR(255) NOT NULL,
                    data_usage INT NOT NULL DEFAULT 0,
                    network VARCHAR(255) NOT NULL,
                    timestamp TIMESTAMP NOT NULL,
                    country VARCHAR(255) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """
                )
            )

            # Create indexes separately for PostgreSQL
            conn.execute(text("CREATE INDEX idx_cdr_sim_id ON cdr_data (sim_id)"))
            conn.execute(text("CREATE INDEX idx_cdr_timestamp ON cdr_data (timestamp)"))
            conn.execute(text("CREATE INDEX idx_cdr_network ON cdr_data (network)"))
            logger.info("Created cdr_data table with indexes")

            # Create billing_data table
            conn.execute(
                text(
                    """
                CREATE TABLE billing_data (
                    id SERIAL PRIMARY KEY,
                    sim_id VARCHAR(255) NOT NULL,
                    account_name VARCHAR(255) NOT NULL,
                    rate_plan VARCHAR(255) NOT NULL,
                    total_usage INT NOT NULL DEFAULT 0,
                    usage_from_plan INT NOT NULL DEFAULT 0,
                    bundle_allowance INT NOT NULL DEFAULT 0,
                    bundle_fee DECIMAL(10, 2) NOT NULL DEFAULT 0.00,
                    usage_out_of_bundle INT NOT NULL DEFAULT 0,
                    charges_out_of_bundle DECIMAL(10, 2) NOT NULL DEFAULT 0.00,
                    total_bill DECIMAL(10, 2) NOT NULL DEFAULT 0.00,
                    billing_cycle VARCHAR(7) NOT NULL,
                    wholesale_plan VARCHAR(255),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (rate_plan) REFERENCES rate_plan(rate_plan),
                    FOREIGN KEY (wholesale_plan) REFERENCES wholesale_plan(wholesale_plan_name)
                )
            """
                )
            )

            # Create indexes for billing_data
            conn.execute(
                text(
                    "CREATE INDEX idx_billing_account_name ON billing_data (account_name)"
                )
            )
            conn.execute(
                text("CREATE INDEX idx_billing_cycle ON billing_data (billing_cycle)")
            )
            conn.execute(
                text("CREATE INDEX idx_billing_sim_id ON billing_data (sim_id)")
            )
            logger.info("Created billing_data table with indexes")

            # Create account_info table
            conn.execute(
                text(
                    """
                CREATE TABLE account_info (
                    id SERIAL PRIMARY KEY,
                    account_name VARCHAR(255) NOT NULL,
                    sim_id VARCHAR(255) NOT NULL,
                    rate_plan VARCHAR(255) NOT NULL,
                    billing_cycle VARCHAR(7) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (rate_plan) REFERENCES rate_plan(rate_plan)
                )
            """
                )
            )

            # Create indexes for account_info
            conn.execute(
                text(
                    "CREATE INDEX idx_account_info_name ON account_info (account_name)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX idx_account_info_cycle ON account_info (billing_cycle)"
                )
            )
            logger.info("Created account_info table with indexes")

            # Create dashboard_metrics table
            conn.execute(
                text(
                    """
                CREATE TABLE dashboard_metrics (
                    id SERIAL PRIMARY KEY,
                    billing_cycle VARCHAR(7) NOT NULL UNIQUE,
                    metric_date DATE NOT NULL,
                    total_revenue DECIMAL(15,2) NOT NULL DEFAULT 0.00,
                    gross_profit DECIMAL(15,2) NOT NULL DEFAULT 0.00,
                    net_profit DECIMAL(15,2) NOT NULL DEFAULT 0.00,
                    total_opex DECIMAL(15,2) NOT NULL DEFAULT 0.00,
                    total_cogs DECIMAL(15,2) NOT NULL DEFAULT 0.00,
                    active_accounts INTEGER NOT NULL DEFAULT 0,
                    active_sims INTEGER NOT NULL DEFAULT 0,
                    new_accounts INTEGER NOT NULL DEFAULT 0,   
                    lost_accounts INTEGER NOT NULL DEFAULT 0,
                    total_usage_gb DECIMAL(15,2) NOT NULL DEFAULT 0.00,
                    avg_cogs_per_account DECIMAL(10,2) NOT NULL DEFAULT 0.00,   
                    avg_opex_per_account DECIMAL(10,2) NOT NULL DEFAULT 0.00,
                    accounts_receivable DECIMAL(15,2) NOT NULL DEFAULT 0.00,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """
                )
            )

            # Create indexes for dashboard_metrics
            conn.execute(
                text(
                    "CREATE INDEX idx_dashboard_billing_cycle ON dashboard_metrics (billing_cycle)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX idx_dashboard_metric_date ON dashboard_metrics (metric_date)"
                )
            )
            logger.info("Created dashboard_metrics table with indexes")

            # Create performance_analytics table
            conn.execute(
                text(
                    """
                CREATE TABLE performance_analytics (
                    id SERIAL PRIMARY KEY,
                    billing_cycle VARCHAR(7) NOT NULL,
                    metric_date DATE NOT NULL,
                    account_name VARCHAR(255) NOT NULL,
                    account_segment VARCHAR(50) NOT NULL DEFAULT 'SMB',
                    payment_performance_score DECIMAL(5,2) NOT NULL DEFAULT 0.00,
                    churn_risk_score DECIMAL(5,2) NOT NULL DEFAULT 0.00,
                    dispute_resolution_days DECIMAL(4,2) NOT NULL DEFAULT 0.00,
                    avg_revenue_per_sim DECIMAL(10,2) NOT NULL DEFAULT 0.00,
                    total_revenue DECIMAL(15,2) NOT NULL DEFAULT 0.00,
                    profitability_score INTEGER NOT NULL DEFAULT 0,
                    credit_utilization_percent DECIMAL(5,2) NOT NULL DEFAULT 0.00,
                    discount_usage_percent DECIMAL(5,2) NOT NULL DEFAULT 0.00,
                    avg_discount_rate DECIMAL(5,2) NOT NULL DEFAULT 0.00,
                    discount_sensitivity VARCHAR(20) NOT NULL DEFAULT 'Medium',
                    optimal_discount_rate DECIMAL(5,2) NOT NULL DEFAULT 0.00,
                    q3_forecast DECIMAL(15,2) NOT NULL DEFAULT 0.00,
                    q4_forecast DECIMAL(15,2) NOT NULL DEFAULT 0.00,
                    yoy_growth_forecast DECIMAL(5,2) NOT NULL DEFAULT 0.00,
                    forecast_confidence_level DECIMAL(5,2) NOT NULL DEFAULT 0.00,
                    total_sims INTEGER NOT NULL DEFAULT 0,
                    total_usage_mb INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT unique_account_billing_cycle UNIQUE (account_name, billing_cycle)
                )
            """
                )
            )

            # Create indexes for performance_analytics
            conn.execute(
                text(
                    "CREATE INDEX idx_perf_account_name ON performance_analytics (account_name)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX idx_perf_billing_cycle ON performance_analytics (billing_cycle)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX idx_perf_account_segment ON performance_analytics (account_segment)"
                )
            )
            logger.info("Created performance_analytics table with indexes")

            conn.commit()
            logger.info("All tables created successfully!")

    except SQLAlchemyError as e:
        logger.error(f"Database error creating tables: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error creating tables: {e}")
        raise


def generate_mock_data():
    """Generate comprehensive mock data with improved data quality and relationships."""
    t0 = time.time()
    logger.info("Starting mock data generation...")

    try:
        # Initialize data containers
        cdr_records = []
        billing_records = []
        account_info = []
        rate_plan_info = []
        wholesale_plan_info = []
        dashboard_metrics_data = []
        performance_analytics_data = []

        # Populate rate plan data
        for bundle_type, fees in bundle_fees.items():
            rate_plan_info.append(
                {
                    "rate_plan": bundle_type,
                    "bundle_allowance": rate_plans[bundle_type],
                    "bundle_fee": fees,
                    "home_rate": home_rate,
                    "row_rate": row_rate_edited,
                }
            )
        logger.info(f"Generated {len(rate_plan_info)} rate plan records")

        # Populate wholesale plan data
        for plan_name, details in wholesale_plans.items():
            wholesale_plan_info.append(
                {
                    "wholesale_plan_name": plan_name,
                    "allowance": details["allowance"],
                    "plan_type": details["plan_type"],
                    "fee": details["fee"],
                    "out_of_bundle_rate_home": details["oob_rate_home"],
                    "out_of_bundle_rate_roaming": details["oob_rate_roaming"],
                }
            )
        logger.info(f"Generated {len(wholesale_plan_info)} wholesale plan records")

        # Select top accounts for weighted selection
        top_accounts = random.sample(accounts, min(10, len(accounts)))

        # Generate unique SIM IDs with better distribution
        sim_count = 2000  # Reduced for faster testing
        sim_ids = set()
        while len(sim_ids) < sim_count:
            sim_id = "2545" + str(random.randint(10**10, 10**11 - 1))
            sim_ids.add(sim_id)

        wholesale_plan_names = list(wholesale_plans.keys())
        logger.info(f"Generated {len(sim_ids)} unique SIM IDs")

        # Generate data for each SIM with progress tracking
        sim_counter = 0
        for sim_id in sim_ids:
            sim_counter += 1
            if sim_counter % 200 == 0:
                logger.info(f"Processed {sim_counter}/{len(sim_ids)} SIMs")

            # Assign account with weighted preference for top accounts
            account = random.choices(
                accounts, weights=[10 if acc in top_accounts else 1 for acc in accounts]
            )[0]

            network = random.choice(networks)
            country = random.choice(countries)
            rate_plan = random.choice(list(rate_plans.keys()))
            wholesale_plan = random.choice(wholesale_plan_names)
            plan_limit = rate_plans[rate_plan]
            bundle_fee = bundle_fees[rate_plan]

            # Generate varied number of records per SIM
            num_records = random.randint(20, 50)  # Reduced for performance
            monthly_usage = defaultdict(int)

            # Generate CDR records for the SIM
            for _ in range(num_records):
                days_ago = random.randint(0, 180)  # Last 6 months
                timestamp = datetime.datetime.now() - datetime.timedelta(
                    days=days_ago,
                    hours=random.randint(0, 23),
                    minutes=random.randint(0, 59),
                )

                # More realistic data usage patterns
                if country == home_country:
                    data_usage = random.randint(50, 500)  # Higher usage at home
                else:
                    data_usage = random.randint(1, 100)  # Lower usage when roaming

                year_month = (timestamp.year, timestamp.month)
                monthly_usage[year_month] += data_usage

                cdr_records.append(
                    {
                        "sim_id": sim_id,
                        "data_usage": data_usage,
                        "network": network,
                        "timestamp": timestamp,
                        "country": country,
                    }
                )

            # Generate billing records for each month
            for (year, month), total_usage in monthly_usage.items():
                if (year < current_year) or (
                    year == current_year and month <= current_month
                ):
                    usage_from_plan = min(total_usage, plan_limit)
                    usage_out_of_bundle = max(0, total_usage - usage_from_plan)
                    charges_out_of_bundle = round(
                        usage_out_of_bundle
                        * (home_rate if country == home_country else row_rate_edited),
                        2,
                    )
                    total_bill = round(bundle_fee + charges_out_of_bundle, 2)
                    billing_cycle = f"{year}-{month:02d}"

                    billing_records.append(
                        {
                            "sim_id": sim_id,
                            "account_name": account,
                            "rate_plan": rate_plan,
                            "total_usage": total_usage,
                            "usage_from_plan": usage_from_plan,
                            "bundle_allowance": plan_limit,
                            "bundle_fee": bundle_fee,
                            "usage_out_of_bundle": usage_out_of_bundle,
                            "charges_out_of_bundle": charges_out_of_bundle,
                            "total_bill": total_bill,
                            "billing_cycle": billing_cycle,
                            "wholesale_plan": wholesale_plan,
                        }
                    )

                    account_info.append(
                        {
                            "account_name": account,
                            "sim_id": sim_id,
                            "rate_plan": rate_plan,
                            "billing_cycle": billing_cycle,
                        }
                    )

        logger.info(f"Generated {len(cdr_records)} CDR records")
        logger.info(f"Generated {len(billing_records)} billing records")

        # Generate dashboard metrics for the last 6 months
        for i in range(6):
            date = datetime.date.today().replace(day=1) - datetime.timedelta(
                days=30 * i
            )
            billing_cycle = date.strftime("%Y-%m")

            # More realistic metrics based on actual data patterns
            active_accounts = random.randint(180, 250) + (6 - i) * 10  # Growing trend
            active_sims = active_accounts * random.randint(8, 20)
            new_accounts = random.randint(15, 35)
            lost_accounts = random.randint(5, 15)
            total_usage_gb = round(active_sims * random.uniform(1.2, 2.8), 2)
            total_revenue = round(active_accounts * random.uniform(1500, 3000), 2)
            total_cogs = round(total_revenue * random.uniform(0.35, 0.45), 2)
            total_opex = round(total_revenue * random.uniform(0.15, 0.25), 2)
            gross_profit = round(total_revenue - total_cogs, 2)
            net_profit = round(gross_profit - total_opex, 2)
            avg_cogs_per_account = round(total_cogs / active_accounts, 2)
            avg_opex_per_account = round(total_opex / active_accounts, 2)
            accounts_receivable = round(total_revenue * random.uniform(0.10, 0.20), 2)

            dashboard_metrics_data.append(
                {
                    "billing_cycle": billing_cycle,
                    "metric_date": date,
                    "total_revenue": total_revenue,
                    "gross_profit": gross_profit,
                    "net_profit": net_profit,
                    "total_opex": total_opex,
                    "total_cogs": total_cogs,
                    "active_accounts": active_accounts,
                    "active_sims": active_sims,
                    "new_accounts": new_accounts,
                    "lost_accounts": lost_accounts,
                    "total_usage_gb": total_usage_gb,
                    "avg_cogs_per_account": avg_cogs_per_account,
                    "avg_opex_per_account": avg_opex_per_account,
                    "accounts_receivable": accounts_receivable,
                }
            )

        # Generate comprehensive performance analytics data
        selected_accounts = random.sample(accounts, min(25, len(accounts)))
        segment_weights = {
            "Enterprise": 0.2,
            "Mid-Market": 0.3,
            "SMB": 0.4,
            "Startup": 0.1,
        }

        for account in selected_accounts:
            for i in range(6):  # Last 6 months
                date = datetime.date.today().replace(day=1) - datetime.timedelta(
                    days=30 * i
                )
                billing_cycle = date.strftime("%Y-%m")

                # Assign segment based on weighted distribution
                segment = random.choices(
                    list(segment_weights.keys()), weights=list(segment_weights.values())
                )[0]

                # Generate correlated metrics based on segment
                if segment == "Enterprise":
                    base_revenue = random.uniform(25000, 80000)
                    payment_score = random.uniform(85, 98)
                    churn_risk = random.uniform(2, 8)
                    profitability = random.randint(85, 98)
                elif segment == "Mid-Market":
                    base_revenue = random.uniform(10000, 35000)
                    payment_score = random.uniform(75, 90)
                    churn_risk = random.uniform(5, 15)
                    profitability = random.randint(70, 85)
                elif segment == "SMB":
                    base_revenue = random.uniform(3000, 15000)
                    payment_score = random.uniform(65, 85)
                    churn_risk = random.uniform(8, 20)
                    profitability = random.randint(55, 75)
                else:  # Startup
                    base_revenue = random.uniform(500, 5000)
                    payment_score = random.uniform(50, 75)
                    churn_risk = random.uniform(15, 35)
                    profitability = random.randint(40, 65)

                total_sims = random.randint(10, 500)

                performance_analytics_data.append(
                    {
                        "billing_cycle": billing_cycle,
                        "metric_date": date,
                        "account_name": account,
                        "account_segment": segment,
                        "payment_performance_score": round(payment_score, 2),
                        "churn_risk_score": round(churn_risk, 2),
                        "dispute_resolution_days": round(random.uniform(1.5, 8.0), 2),
                        "avg_revenue_per_sim": round(base_revenue / total_sims, 2),
                        "total_revenue": round(base_revenue, 2),
                        "profitability_score": profitability,
                        "credit_utilization_percent": round(random.uniform(25, 85), 2),
                        "discount_usage_percent": round(random.uniform(15, 60), 2),
                        "avg_discount_rate": round(random.uniform(3, 18), 2),
                        "discount_sensitivity": random.choices(
                            ["High", "Medium", "Low"], weights=[0.3, 0.5, 0.2]
                        )[0],
                        "optimal_discount_rate": round(random.uniform(4, 12), 2),
                        "q3_forecast": round(
                            base_revenue * random.uniform(1.05, 1.25), 2
                        ),
                        "q4_forecast": round(
                            base_revenue * random.uniform(1.10, 1.35), 2
                        ),
                        "yoy_growth_forecast": round(random.uniform(-5, 35), 2),
                        "forecast_confidence_level": round(random.uniform(75, 96), 2),
                        "total_sims": total_sims,
                        "total_usage_mb": random.randint(5000, 100000),
                    }
                )

        logger.info(
            f"Generated {len(dashboard_metrics_data)} dashboard metrics records"
        )
        logger.info(
            f"Generated {len(performance_analytics_data)} performance analytics records"
        )
        logger.info(f"Mock data generation completed in {time.time() - t0:.2f} seconds")

        return (
            pd.DataFrame(cdr_records),
            pd.DataFrame(billing_records),
            pd.DataFrame(account_info),
            pd.DataFrame(rate_plan_info),
            pd.DataFrame(wholesale_plan_info),
            pd.DataFrame(dashboard_metrics_data),
            pd.DataFrame(performance_analytics_data),
        )

    except Exception as e:
        logger.error(f"Error generating mock data: {e}")
        raise


def insert_mock_data():
    """Insert mock data into PostgreSQL tables with improved error handling."""
    try:
        logger.info("Starting data insertion process...")

        # Create tables first
        create_tables()

        # Generate mock data
        (
            cdr_data,
            billing_data,
            account_data,
            rate_plan_data,
            wholesale_plan_data,
            dashboard_data,
            performance_data,
        ) = generate_mock_data()

        with engine.connect() as connection:
            with connection.begin():
                # Insert reference data first (required by foreign keys)
                logger.info("Inserting reference data...")

                rate_plan_data.to_sql(
                    "rate_plan",
                    connection,
                    if_exists="append",
                    index=False,
                    chunksize=1000,
                )
                logger.info(f"Inserted {len(rate_plan_data)} rate plan records")

                wholesale_plan_data.to_sql(
                    "wholesale_plan",
                    connection,
                    if_exists="append",
                    index=False,
                    chunksize=1000,
                )
                logger.info(
                    f"Inserted {len(wholesale_plan_data)} wholesale plan records"
                )

                # Insert transactional data
                logger.info("Inserting transactional data...")

                cdr_data.to_sql(
                    "cdr_data",
                    connection,
                    if_exists="append",
                    index=False,
                    chunksize=5000,
                )
                logger.info(f"Inserted {len(cdr_data)} CDR records")

                billing_data.to_sql(
                    "billing_data",
                    connection,
                    if_exists="append",
                    index=False,
                    chunksize=5000,
                )
                logger.info(f"Inserted {len(billing_data)} billing records")

                account_data.to_sql(
                    "account_info",
                    connection,
                    if_exists="append",
                    index=False,
                    chunksize=5000,
                )
                logger.info(f"Inserted {len(account_data)} account records")

                # Insert analytics data
                logger.info("Inserting analytics data...")

                dashboard_data.to_sql(
                    "dashboard_metrics",
                    connection,
                    if_exists="append",
                    index=False,
                    chunksize=1000,
                )
                logger.info(f"Inserted {len(dashboard_data)} dashboard metrics records")

                performance_data.to_sql(
                    "performance_analytics",
                    connection,
                    if_exists="append",
                    index=False,
                    chunksize=1000,
                )
                logger.info(
                    f"Inserted {len(performance_data)} performance analytics records"
                )

                logger.info("All data inserted successfully!")

    except SQLAlchemyError as e:
        logger.error(f"Database error during insertion: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during insertion: {e}")
        raise


def verify_data():
    """Verify that data was inserted correctly."""
    try:
        with engine.connect() as conn:
            tables = [
                "rate_plan",
                "wholesale_plan",
                "cdr_data",
                "billing_data",
                "account_info",
                "dashboard_metrics",
                "performance_analytics",
            ]

            logger.info("Verifying data insertion...")
            for table in tables:
                result = conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
                count = result.scalar()
                logger.info(f"Table {table}: {count:,} records")

    except Exception as e:
        logger.error(f"Error verifying data: {e}")


if __name__ == "__main__":
    try:
        logger.info("Starting mock data generation script...")
        insert_mock_data()
        verify_data()
        logger.info("Script completed successfully!")

    except KeyboardInterrupt:
        logger.info("Script interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Script failed: {e}")
        sys.exit(1)
