
import json
import time
import boto3
import praw
import os
from dotenv import load_dotenv, find_dotenv
import requests

# -------------------------------------------------------------
# 1. Load environment variables from .env
# -------------------------------------------------------------
from pathlib import Path
load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

print("Loaded client ID:", os.getenv("REDDIT_CLIENT_ID"))

# Verify environment variables are loaded
REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET")
REDDIT_USER_AGENT = os.getenv("REDDIT_USER_AGENT")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
KINESIS_STREAM_NAME = os.getenv("KINESIS_STREAM_NAME", "reddit-stream")

if not all([REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT, KINESIS_STREAM_NAME]):
    raise EnvironmentError("Missing environment variables. Check your .env file.")

# -------------------------------------------------------------
# 2. Initialize Reddit API
# -------------------------------------------------------------
reddit = praw.Reddit(
    client_id=REDDIT_CLIENT_ID,
    client_secret=REDDIT_CLIENT_SECRET,
    user_agent=REDDIT_USER_AGENT
)
reddit.read_only = True
print("Reddit API connected:", reddit.read_only)

# -------------------------------------------------------------
# 3. Initialize AWS Kinesis client
# -------------------------------------------------------------
try:
    kinesis = boto3.client("kinesis", region_name=AWS_REGION)
    streams = kinesis.list_streams()["StreamNames"]
    print("Connected to AWS Kinesis. Available streams:", streams)
except Exception as e:
    raise SystemExit(f"Could not connect to Kinesis: {e}")

# -------------------------------------------------------------
# 4. Function to stream Reddit posts into Kinesis
# -------------------------------------------------------------


def stream_reddit_posts(subreddits):
    print(f"Streaming new posts from: {subreddits}")
    url = f"https://www.reddit.com/r/{subreddits}/new.json?limit=10"
    headers = {"User-Agent": REDDIT_USER_AGENT}

    last_seen = set()

    while True:
        try:
            response = requests.get(url, headers=headers)
            if response.status_code != 200:
                print(f"[WARN] Reddit returned {response.status_code}")
                time.sleep(10)
                continue

            data = response.json()
            for post in data["data"]["children"]:
                submission = post["data"]
                post_id = submission["id"]

                if post_id in last_seen:
                    continue

                last_seen.add(post_id)

                record = {
                    "id": post_id,
                    "title": submission["title"],
                    "text": submission.get("selftext", ""),
                    "subreddit": submission["subreddit"],
                    "created_utc": submission["created_utc"],
                    "score": submission["score"],
                    "num_comments": submission["num_comments"],
                    "url": f"https://www.reddit.com{submission['permalink']}"
                }

                try:
                    resp = kinesis.put_record(
                        StreamName=KINESIS_STREAM_NAME,
                        Data=json.dumps(record),
                        PartitionKey=record["subreddit"]
                    )
                    print(f"[SENT] {record['title'][:80]} | SequenceNumber: {resp['SequenceNumber']}")
                except Exception as e:
                    print(f"[ERROR] Failed to send record: {e}")

            time.sleep(30)  # poll every 30 seconds

        except KeyboardInterrupt:
            print("Stopped by user.")
            break
        except Exception as e:
            print(f"[ERROR] Loop error: {e}")
            time.sleep(15)

if __name__ == "__main__":
    try:
        stream_reddit_posts("technology+MachineLearning+datascience")
    except KeyboardInterrupt:
        print("Stopped by user.")
    except Exception as e:
        print(f"Error: {e}")
