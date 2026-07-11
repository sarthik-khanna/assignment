import requests
import re
import os

def download_file_from_google_drive(id, destination):
    URL = "https://docs.google.com/uc?export=download"
    session = requests.Session()
    response = session.get(URL, params={'id': id}, stream=True)
    token = get_confirm_token(response)
    if token:
        params = {'id': id, 'confirm': token}
        response = session.get(URL, params=params, stream=True)
    save_response_content(response, destination)

def get_confirm_token(response):
    for key, value in response.cookies.items():
        if key.startswith('download_warning'):
            return value
    html = response.text
    match = re.search(r'confirm=([a-zA-Z0-9_]+)', html)
    if match:
        return match.group(1)
    return None

def save_response_content(response, destination):
    CHUNK_SIZE = 32768
    with open(destination, "wb") as f:
        for chunk in response.iter_content(CHUNK_SIZE):
            if chunk:
                f.write(chunk)

if __name__ == "__main__":
    sentiment_id = "1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf"
    trader_id = "1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs"
    print("Downloading Bitcoin Market Sentiment Dataset...")
    download_file_from_google_drive(sentiment_id, "btc_sentiment.csv")
    print("Bitcoin Sentiment downloaded successfully!")
    print("Downloading Historical Trader Dataset...")
    download_file_from_google_drive(trader_id, "trader_data.csv")
    print("Historical Trader data downloaded successfully!")
