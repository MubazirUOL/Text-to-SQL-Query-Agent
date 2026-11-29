import sqlite3

# 1. Connect to the database (creates the file if it doesn't exist)
with sqlite3.connect("ecommerce.db") as conn:
    # 2. Create a cursor object
    cursor = conn.cursor()
    
    # 3. Execute a query
    cursor.execute("Select * from categories;")
    
    # 4. Fetch the results
    rows = cursor.fetchall()
    for row in rows:
        print(row)
