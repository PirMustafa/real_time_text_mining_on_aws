# Real-Time Reddit Data Mining on AWS

This project implements a real-time data ingestion pipeline that streams Reddit posts from selected subreddits into AWS for further analysis and data mining. The architecture uses AWS Kinesis and Firehose to move data from Reddit to an S3 data lake.

---

## Project Overview

**Goal:**  
Collect and store live Reddit posts from data-related subreddits in real time using AWS cloud infrastructure.

**Architecture:**
Reddit → Python (requests) → Kinesis Data Stream → Firehose → S3


---

## Components Implemented

### 1. Reddit API Integration
- Uses Reddit’s public JSON API (`/r/<subreddit>/new.json`) for read-only access (no login required).
- Fetches the latest posts from:
  - `technology`
  - `MachineLearning`
  - `datascience`

### 2. AWS Kinesis Data Stream
- Configured a stream named `reddit-stream` in region `us-east-1`.
- Receives and buffers incoming Reddit posts.

### 3. AWS Kinesis Firehose
- Delivery stream `KDS-S3-33Pk5-reddit-stream` connected to the Kinesis Data Stream as its source.
- Automatically delivers data to S3 in near real time.

### 4. AWS S3 Data Lake
- Bucket: `reddit-data-mining-bucket`
- Prefix: `raw-data/`
- Stores incoming Reddit JSON data in hourly partitions.

---

## Local Setup

### Prerequisites
- Python 3.10+
- AWS CLI configured (`aws configure`)
- Reddit API credentials (created at [https://www.reddit.com/prefs/apps](https://www.reddit.com/prefs/apps))

### Installation
```bash
git clone <your-repo-url>
cd real_time_text_mining_on_aws
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
