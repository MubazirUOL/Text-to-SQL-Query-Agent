import os
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from faker import Faker

# Deterministic seeding so all 3 team members get identical query results
SEED = 42
random.seed(SEED)
fake = Faker()
Faker.seed(SEED)

# Resolve paths relative to project root regardless of where the script is invoked
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = str(DATA_DIR / "ecommerce.db")
SCHEMA_OUTPUT_PATH = str(DATA_DIR / "schema_context.txt")


def create_tables(cursor: sqlite3.Cursor) -> None:
    cursor.executescript(
        """
        PRAGMA foreign_keys = ON;

        DROP TABLE IF EXISTS reviews;
        DROP TABLE IF EXISTS order_items;
        DROP TABLE IF EXISTS orders;
        DROP TABLE IF EXISTS products;
        DROP TABLE IF EXISTS suppliers;
        DROP TABLE IF EXISTS categories;
        DROP TABLE IF EXISTS customers;

        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            country TEXT NOT NULL,
            city TEXT NOT NULL,
            loyalty_tier TEXT NOT NULL CHECK (loyalty_tier IN ('Bronze', 'Silver', 'Gold', 'Platinum')),
            signup_date TEXT NOT NULL
        );

        CREATE TABLE categories (
            category_id INTEGER PRIMARY KEY AUTOINCREMENT,
            category_name TEXT UNIQUE NOT NULL,
            department TEXT NOT NULL
        );

        CREATE TABLE suppliers (
            supplier_id INTEGER PRIMARY KEY AUTOINCREMENT,
            supplier_name TEXT NOT NULL,
            country TEXT NOT NULL,
            lead_time_days INTEGER NOT NULL
        );

        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_name TEXT NOT NULL,
            category_id INTEGER NOT NULL,
            supplier_id INTEGER NOT NULL,
            unit_price REAL NOT NULL,
            cost_price REAL NOT NULL,
            stock_quantity INTEGER NOT NULL,
            FOREIGN KEY (category_id) REFERENCES categories(category_id),
            FOREIGN KEY (supplier_id) REFERENCES suppliers(supplier_id)
        );

        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER NOT NULL,
            order_date TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('Delivered', 'Shipped', 'Processing', 'Cancelled', 'Returned')),
            shipping_cost REAL NOT NULL,
            discount_amount REAL NOT NULL DEFAULT 0.0,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );

        CREATE TABLE order_items (
            order_item_id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            unit_price_at_purchase REAL NOT NULL,
            FOREIGN KEY (order_id) REFERENCES orders(order_id),
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        );

        CREATE TABLE reviews (
            review_id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER NOT NULL,
            customer_id INTEGER NOT NULL,
            rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
            review_date TEXT NOT NULL,
            verified_purchase INTEGER NOT NULL CHECK (verified_purchase IN (0, 1)),
            FOREIGN KEY (product_id) REFERENCES products(product_id),
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );
        """
    )


def populate_data(cursor: sqlite3.Cursor) -> None:
    start_date = date(2024, 1, 1)
    end_date = date(2026, 10, 31)

    # 1. Categories (8 rows)
    categories_data = [
        ("Laptops & Computers", "Electronics"),
        ("Smartphones & Tablets", "Electronics"),
        ("Audio & Headphones", "Electronics"),
        ("Men's Apparel", "Fashion"),
        ("Women's Apparel", "Fashion"),
        ("Kitchen Appliances", "Home & Living"),
        ("Furniture & Decor", "Home & Living"),
        ("Fitness & Outdoor", "Sports"),
    ]
    cursor.executemany(
        "INSERT INTO categories (category_name, department) VALUES (?, ?);",
        categories_data,
    )

    # 2. Suppliers (15 rows)
    supplier_countries = ["USA", "Germany", "China", "Japan", "South Korea", "UK", "Vietnam"]
    suppliers_data = [
        (f"{fake.company()} Supply", random.choice(supplier_countries), random.randint(3, 28))
        for _ in range(15)
    ]
    cursor.executemany(
        "INSERT INTO suppliers (supplier_name, country, lead_time_days) VALUES (?, ?, ?);",
        suppliers_data,
    )

    # 3. Customers (300 rows)
    countries_cities = [
        ("USA", ["New York", "Austin", "Seattle", "Chicago"]),
        ("UK", ["London", "Manchester", "Birmingham"]),
        ("Germany", ["Berlin", "Munich", "Hamburg"]),
        ("Canada", ["Toronto", "Vancouver", "Montreal"]),
        ("UAE", ["Dubai", "Abu Dhabi"]),
        ("Australia", ["Sydney", "Melbourne"]),
    ]
    tiers = ["Bronze", "Silver", "Gold", "Platinum"]
    tier_weights = [0.45, 0.30, 0.18, 0.07]

    customers_data = []
    customer_signups = {}
    used_emails = set()

    for cid in range(1, 301):
        name = fake.name()
        email = f"user{cid}_{fake.user_name()}@{fake.free_email_domain()}"
        while email in used_emails:
            email = f"user{cid}_{random.randint(100,999)}@example.com"
        used_emails.add(email)

        country, cities = random.choice(countries_cities)
        city = random.choice(cities)
        tier = random.choices(tiers, weights=tier_weights, k=1)[0]
        signup_dt = fake.date_between(start_date=start_date, end_date=date(2026, 6, 1))
        customer_signups[cid] = signup_dt

        customers_data.append((name, email, country, city, tier, signup_dt.isoformat()))

    cursor.executemany(
        """
        INSERT INTO customers (full_name, email, country, city, loyalty_tier, signup_date)
        VALUES (?, ?, ?, ?, ?, ?);
        """,
        customers_data,
    )

    # 4. Products (80 rows)
    product_templates = {
        1: ["ProBook Laptop", "UltraSlim Notebook", "Gaming Workstation", "2-in-1 Convertible PC"],
        2: ["Flagship 5G Phone", "Mini Tablet Pro", "Budget Smartphone", "E-Reader Touch"],
        3: ["Noise-Cancelling Headphones", "Wireless Earbuds", "Studio Monitor Speakers", "Bluetooth Soundbar"],
        4: ["Merino Wool Sweater", "Slim Chino Pants", "Waterproof Parka", "Oxford Dress Shirt"],
        5: ["Cashmere Cardigan", "Tailored Blazer", "Linen Summer Dress", "High-Waist Denim"],
        6: ["Espresso Machine", "Air Fryer XL", "High-Speed Blender", "Smart Rice Cooker"],
        7: ["Ergonomic Office Chair", "Standing Desk Frame", "Minimalist Floor Lamp", "Oak Bookshelf"],
        8: ["Adjustable Dumbbell Set", "Carbon Road Helmet", "Insulated Trail Backpack", "Yoga Mat Pro"],
    }

    products_data = []
    product_prices = {}
    pid = 1
    for cat_id, names in product_templates.items():
        for base_name in names:
            for variant in ["Standard", "Pro", "Lite"]:
                if pid > 80:
                    break
                full_name = f"{base_name} ({variant})"
                supplier_id = random.randint(1, 15)
                base_price = {
                    1: random.uniform(650, 2200),
                    2: random.uniform(250, 1200),
                    3: random.uniform(60, 400),
                    4: random.uniform(35, 220),
                    5: random.uniform(45, 280),
                    6: random.uniform(70, 550),
                    7: random.uniform(90, 750),
                    8: random.uniform(30, 320),
                }[cat_id]
                unit_price = round(base_price, 2)
                cost_price = round(unit_price * random.uniform(0.45, 0.70), 2)
                stock = random.randint(0, 250)

                product_prices[pid] = unit_price
                products_data.append((full_name, cat_id, supplier_id, unit_price, cost_price, stock))
                pid += 1

    cursor.executemany(
        """
        INSERT INTO products (product_name, category_id, supplier_id, unit_price, cost_price, stock_quantity)
        VALUES (?, ?, ?, ?, ?, ?);
        """,
        products_data,
    )

    # 5. Orders (1,200 rows) & 6. Order Items (~2,600 rows)
    statuses = ["Delivered", "Shipped", "Processing", "Cancelled", "Returned"]
    status_weights = [0.68, 0.12, 0.08, 0.07, 0.05]

    orders_data = []
    order_items_data = []
    delivered_purchases = []  # Track (customer_id, product_id, order_date) for verified reviews

    for oid in range(1, 1201):
        cid = random.randint(1, 300)
        signup_dt = customer_signups[cid]
        order_dt = fake.date_between(start_date=signup_dt, end_date=end_date)
        status = random.choices(statuses, weights=status_weights, k=1)[0]
        shipping = random.choice([0.0, 5.99, 9.99, 14.99])
        discount = random.choices([0.0, 10.0, 25.0, 50.0], weights=[0.65, 0.20, 0.10, 0.05], k=1)[0]

        orders_data.append((cid, order_dt.isoformat(), status, shipping, discount))

        num_items = random.randint(1, 4)
        chosen_products = random.sample(range(1, len(products_data) + 1), k=num_items)
        for p_id in chosen_products:
            qty = random.choices([1, 2, 3, 4], weights=[0.65, 0.22, 0.09, 0.04], k=1)[0]
            # Slight historical price variance (+/- 5%)
            hist_price = round(product_prices[p_id] * random.uniform(0.95, 1.05), 2)
            order_items_data.append((oid, p_id, qty, hist_price))

            if status == "Delivered":
                delivered_purchases.append((cid, p_id, order_dt))

    cursor.executemany(
        """
        INSERT INTO orders (customer_id, order_date, status, shipping_cost, discount_amount)
        VALUES (?, ?, ?, ?, ?);
        """,
        orders_data,
    )
    cursor.executemany(
        """
        INSERT INTO order_items (order_id, product_id, quantity, unit_price_at_purchase)
        VALUES (?, ?, ?, ?);
        """,
        order_items_data,
    )

    # 7. Reviews (450 rows - mostly verified buyers after delivery)
    reviews_data = []
    sampled_purchases = random.sample(delivered_purchases, k=min(400, len(delivered_purchases)))
    for cid, p_id, order_dt in sampled_purchases:
        rev_dt = min(end_date, order_dt + timedelta(days=random.randint(3, 30)))
        rating = random.choices([1, 2, 3, 4, 5], weights=[0.05, 0.07, 0.13, 0.32, 0.43], k=1)[0]
        reviews_data.append((p_id, cid, rating, rev_dt.isoformat(), 1))

    # Add 50 unverified reviews
    for _ in range(50):
        cid = random.randint(1, 300)
        p_id = random.randint(1, len(products_data))
        rev_dt = fake.date_between(start_date=customer_signups[cid], end_date=end_date)
        rating = random.randint(1, 5)
        reviews_data.append((p_id, cid, rating, rev_dt.isoformat(), 0))

    cursor.executemany(
        """
        INSERT INTO reviews (product_id, customer_id, rating, review_date, verified_purchase)
        VALUES (?, ?, ?, ?, ?);
        """,
        reviews_data,
    )


def export_schema_context(db_path: str, output_path: str) -> str:
    """Extracts DDL, categorical values, and 3 sample rows per table for LLM prompting."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cursor = conn.cursor()

    tables = cursor.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
    ).fetchall()

    categorical_hints = {
        "customers": ["loyalty_tier", "country"],
        "categories": ["department"],
        "orders": ["status"],
    }

    sections = [
        "-- SQLite E-Commerce Database Schema & Sample Context",
        "-- All dates follow ISO-8601 format: YYYY-MM-DD",
    ]

    for table_name, ddl in tables:
        rows = cursor.execute(f"SELECT * FROM {table_name} LIMIT 3;").fetchall()
        col_names = [desc[0] for desc in cursor.description]

        hint_lines = []
        for col in categorical_hints.get(table_name, []):
            distinct_vals = [
                r[0] for r in cursor.execute(f"SELECT DISTINCT {col} FROM {table_name};").fetchall()
            ]
            hint_lines.append(f"-- Distinct {col} values: {distinct_vals}")

        sample_lines = [f"-- Columns: {col_names}"]
        for r in rows:
            sample_lines.append(f"--   {r}")

        block = "\n".join([ddl + ";", *hint_lines, *sample_lines])
        sections.append(block)

    conn.close()
    full_context = "\n\n".join(sections)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_context)

    return full_context


def verify_database(db_path: str) -> None:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cursor = conn.cursor()

    print("=== Table Row Counts ===")
    tables = ["customers", "categories", "suppliers", "products", "orders", "order_items", "reviews"]
    for t in tables:
        count = cursor.execute(f"SELECT COUNT(*) FROM {t};").fetchone()[0]
        print(f"  {t:<14}: {count:,} rows")

    print("\n=== Sample Multi-Join Sanity Query (Top 3 Departments by Delivered Revenue) ===")
    sample_query = """
        SELECT
            c.department,
            ROUND(SUM(oi.quantity * oi.unit_price_at_purchase), 2) AS gross_revenue
        FROM order_items oi
        JOIN orders o ON oi.order_id = o.order_id
        JOIN products p ON oi.product_id = p.product_id
        JOIN categories c ON p.category_id = c.category_id
        WHERE o.status = 'Delivered'
        GROUP BY c.department
        ORDER BY gross_revenue DESC
        LIMIT 3;
    """
    for row in cursor.execute(sample_query).fetchall():
        print(f"  {row[0]:<16}: ${row[1]:,.2f}")

    conn.close()


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    create_tables(cursor)
    populate_data(cursor)
    conn.commit()
    conn.close()

    schema_text = export_schema_context(DB_PATH, SCHEMA_OUTPUT_PATH)
    verify_database(DB_PATH)
    print(f"\nSaved schema context ({len(schema_text)} chars) to '{SCHEMA_OUTPUT_PATH}'.")