import pandas as pd
from sqlalchemy import create_engine

# Datos de conexión a PostgreSQL
USER = "postgres"
PASSWORD = "PostData"     
HOST = "localhost"
PORT = "5432"
DB = "dataRender"              # <-- tu base de datos

def get_engine():
    """Crea y devuelve el motor de conexión a PostgreSQL."""
    conn_str = f"postgresql+psycopg2://{USER}:{PASSWORD}@{HOST}:{PORT}/{DB}"
    return create_engine(conn_str)

def cargar_dataset():
    """Carga todos los datos desde credit_data en PostgreSQL."""
    engine = get_engine()
    query = "SELECT * FROM credit_data;"
    df = pd.read_sql(query, engine)
    return df

def cargar_columnas(columnas):
    """Carga solo algunas columnas"""
    engine = get_engine()
    cols = ", ".join(columnas)
    query = f"SELECT {cols} FROM credit_data;"
    return pd.read_sql(query, engine)

def cargar_filtro(columna, valor):
    """Trae datos filtrados por una columna específica"""
    engine = get_engine()
    query = f"SELECT * FROM credit_data WHERE {columna} = '{valor}';"
    return pd.read_sql(query, engine)
