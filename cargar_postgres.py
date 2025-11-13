import pandas as pd
from sqlalchemy import create_engine

# Cargar dataset
df = pd.read_pickle("data/data_limpia.pkl")

# Conexión Postgres
USER = "postgres"
PASSWORD = "PostData" 
HOST = "localhost"
PORT = "5432"
DB = "dataRender"

engine = create_engine(f"postgresql+psycopg2://{USER}:{PASSWORD}@{HOST}:{PORT}/{DB}")

# Cargar tabla
df.to_sql("credit_data", engine, if_exists="replace", index=False)

print("Datos cargados exitosamente en dataRender.")
