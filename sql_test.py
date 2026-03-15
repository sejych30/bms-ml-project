from os import getenv
from dotenv import load_dotenv
from mssql_python import connect
import pandas as pd

load_dotenv()

conn = connect(getenv("SQL_CONNECTION_STRING"))

query = "SELECT TOP 5 * FROM dbo.uv_ContainerSummary_Training"

df = pd.read_sql_query(query, conn)

print(df.head())

conn.close()
