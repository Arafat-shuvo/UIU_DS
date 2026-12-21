"""SQLite analytics: table creation, joins, aggregates, and window functions."""
import sqlite3
con=sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE customers(id INTEGER PRIMARY KEY,name TEXT,city TEXT);
CREATE TABLE orders(id INTEGER PRIMARY KEY,customer_id INTEGER,date TEXT,amount REAL,
 FOREIGN KEY(customer_id) REFERENCES customers(id));
""")
con.executemany("INSERT INTO customers VALUES (?,?,?)",[(1,"Nadia","Dhaka"),(2,"Rafi","Chattogram"),(3,"Mina","Dhaka")])
con.executemany("INSERT INTO orders VALUES (?,?,?,?)",[(101,1,"2026-01-05",1200),(102,1,"2026-02-10",800),(103,2,"2026-02-12",1500),(104,3,"2026-02-15",600)])
q="""SELECT c.city,COUNT(o.id),ROUND(SUM(o.amount),2),ROUND(AVG(o.amount),2)
FROM customers c JOIN orders o ON o.customer_id=c.id GROUP BY c.city ORDER BY 3 DESC"""
print(list(con.execute(q)))
w="""SELECT customer_id,id,amount,RANK() OVER(PARTITION BY customer_id ORDER BY amount DESC)
FROM orders"""
print(list(con.execute(w))); con.close()
