
import re
import time
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

API_KEY = "AIzaSyCnVPmIJS_W_ooAgxQgw35ENTVJy4Bbusg"

MAX_COMMENTS = 500  # Maximum number of comments to fetch

def extract_video_id(url):
    pattern = r"(?:v=|youtu\.be/)([a-zA-Z0-9_-]+)"
    match = re.search(pattern, url)
    return match.group(1) if match else None

def get_all_comments(url, max_comments=MAX_COMMENTS):
    video_id = extract_video_id(url)
    if not video_id:
        raise Exception("Invalid YouTube URL")

    youtube = build("youtube", "v3", developerKey=API_KEY)
    comments = []
    next_page_token = None

    while True:
        try:
            request = youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=100,
                pageToken=next_page_token,
                textFormat="plainText"
            )

            # Retry mechanism for temporary failures
            for attempt in range(3):
                try:
                    response = request.execute()
                    break
                except HttpError as e:
                    print(f"HttpError on attempt {attempt+1}: {e}")
                    time.sleep(2)
            else:
                print("Failed after 3 retries, stopping fetch.")
                break

            for item in response.get("items", []):
                text = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
                if text and text.strip() != "":
                    comments.append(text)
                    if len(comments) % 100 == 0:
                        print(f"Fetched {len(comments)} comments so far...")

                if len(comments) >= max_comments:
                    return comments

            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break

        except Exception as e:
            print(f"Error fetching comments: {e}")
            break

    print(f"Total comments fetched: {len(comments)}")
    return comments
