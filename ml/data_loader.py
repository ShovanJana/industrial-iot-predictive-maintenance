import pandas as pd
from sqlalchemy import create_engine
from settings import postgres_url

def load_data(URL=None, table_name="ml_data"):
    
    
    connection_url = URL or postgres_url()
    engine = create_engine(connection_url, echo=False)
    query = f"""
        SELECT * FROM {table_name} 
        ORDER BY time_stamp
    """
    
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)

    return df

def load_train_test_data():
    df = load_data()
    df['time_stamp'] = pd.to_datetime(df['time_stamp'])
    df= df.dropna(subset=['vibration_lag_1',
                          'vibration_lag_24',
                          'failure_next_24h']).reset_index(drop=True)
    
    #Remove leakage features
    df_train_test= df.drop(columns=['failure','machine_health'])
    
    df_train_test= df_train_test.sort_values(by='time_stamp')
    
    df_train= df_train_test[df_train_test['time_stamp'] < '2024-01-01']
    df_test= df_train_test[(df_train_test['time_stamp'] >= '2024-01-01') & (df_train_test['time_stamp'] < '2026-12-31')]

    
    X_train= df_train.drop(columns=['time_stamp','failure_next_24h'])
    y_train= df_train['failure_next_24h']

    X_test= df_test.drop(columns=['time_stamp','failure_next_24h'])
    y_test= df_test['failure_next_24h']

    return X_train, y_train, X_test, y_test
   
