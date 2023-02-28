import os
import time
import requests


stream_name = 'nts1'

stream_url = {
        'nts1': 'https://stream-relay-geo.ntslive.net/stream',
        'nts2': 'https://stream-relay-geo.ntslive.net/stream2',
        'nts-42f': 'https://stream-mixtape-geo.ntslive.net/mixtape5/64.aac',
}[stream_name]


print(f'Recording from stream {stream_url}')
print('Press CTRL+C to finish')

LENGTH = 30
WAIT = 60

SAVE_DIR = os.path.join('./development/', stream_name)

if not os.path.exists(SAVE_DIR):
    os.mkdir(SAVE_DIR)
    print(f'made {SAVE_DIR}')


run = True

def record():
    global run
    fn = time.strftime('%Y%m%d%H%M%S.wav')
    start = time.time()
    r = requests.get(stream_url, stream=True)
    print(f' - starting {fn}')
    with open(os.path.join(SAVE_DIR, fn), 'wb') as f:
        try:
            for block in r.iter_content(1024):
                f.write(block)
                if time.time() > start + LENGTH:
                    break

        except KeyboardInterrupt:
            print('\nFinishing up')
            run = False

        print(f'   wrote to {fn}')

while run:
    try:
        record()
        print(f'   waiting {WAIT}s...')
        time.sleep(WAIT)

    except KeyboardInterrupt:
        print('\n - Finished')
        run = False
