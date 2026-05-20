from youtube_comment_downloader import YoutubeCommentDownloader
import pandas as pd

downloader = YoutubeCommentDownloader()

video_url = 'https://www.youtube.com/live/b0yw06rMBAY?si=9glU4Bxp9tS8cQ57'

print("Sedang mengambil komentar... Mohon tunggu.")

data = []
count = 0
limit = 2000

try:
    generator = downloader.get_comments_from_url(video_url)
    for comment in generator:
        data.append({
            'author': comment['author'],
            'text': comment['text'],
            'time': comment['time']
        })
        count += 1

        if count >= limit:
            break

    df = pd.DataFrame(data)
    df.to_csv('komentar_windah_raw.csv', index=False, encoding='utf-8')

    print(f"Selesai! Berhasil mengambil {len(df)} komentar.")
    print("File disimpan dengan nama: komentar_windah_raw.csv")

except Exception as e:
    print(f"Terjadi kesalahan: {e}")