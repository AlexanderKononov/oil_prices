import os
from datetime import datetime
import pandas as pd
import yfinance as yf
from fredapi import Fred
import requests
from dotenv import load_dotenv

load_dotenv()
FRED_KEY = os.getenv("FRED_API_KEY")

def fetch_brent(start="2010-01-01", end=None):
    # Yahoo symbol for Brent
    ticker = "BZ=F"
    df = yf.download(ticker, start=start, end=end, progress=False)
    #df = df['Adj Close'].rename('brent').to_frame()
    df.index = pd.to_datetime(df.index).to_period('D').to_timestamp()
    df.to_csv("data/raw/brent_yf.csv")
    return df

def fetch_indpro():
    fred = Fred(api_key=FRED_KEY)
    s = fred.get_series('INDPRO')  # monthly
    df = s.to_frame(name='indpro')
    df.to_csv("data/raw/indpro.csv")
    return df

def fetch_eia_pet_data():
    """Read PET.txt file and save in standard CSV format"""
    import json
    
    pet_file_path = "data/raw/PET.txt"
    
    # Read the PET file as JSON
    with open(pet_file_path, 'r') as file:
        data = json.load(file)
    
    # Extract the data portion
    series_data = data['data']
    
    # Create a DataFrame from the series data
    # The data appears to be in format [["date", value], ...]
    dates = [item[0] for item in series_data]
    values = [item[1] for item in series_data]
    
    df = pd.DataFrame({
        'date': dates,
        'value': values
    })
    
    # Convert date column to proper datetime format
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    
    # Save to standard CSV format
    df.to_csv("data/raw/eia_pet_data.csv", index=False)
    
    return df


def fetch_eia_imports_data():
    """Read PET_IMPORTS.txt file and save in standard CSV format"""
    import json
    
    pet_imports_file_path = "data/raw/PET_IMPORTS.txt"
    
    # Read the PET_IMPORTS file as JSON
    with open(pet_imports_file_path, 'r') as file:
        data = json.load(file)
    
    # Extract the data portion
    series_data = data['data']
    
    # Create a DataFrame from the series data
    # The data appears to be in format [["date", value], ...]
    dates = [item[0] for item in series_data]
    values = [item[1] for item in series_data]
    
    df = pd.DataFrame({
        'date': dates,
        'value': values
    })
    
    # Convert date column to proper datetime format
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    
    # Save to standard CSV format
    df.to_csv("data/raw/eia_imports_data.csv", index=False)
    
    return df

fetch_eia_pet_data()