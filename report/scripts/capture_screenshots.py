import asyncio, sys
from playwright.async_api import async_playwright
OUT='/home/claude/report/figures/'
async def shot(p, name, session, wait, speed='4', present=False):
    b = await p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox'])
    pg = await b.new_page(viewport={'width':1440,'height':900}, device_scale_factor=2)
    url = f'http://127.0.0.1:8765/?session={session}'
    await pg.goto(url); await pg.wait_for_timeout(1200)
    if wait>0:
        await pg.click(f'button[data-speed="{speed}"]')
        await pg.click('#playButton')
        await pg.wait_for_timeout(wait*1000)
    await pg.screenshot(path=OUT+name+'.png')
    await b.close()
async def main():
    async with async_playwright() as p:
        jobs=[('ss1_initial','replay:1',0),('ss2_replay_mid','replay:1',14),('ss3_replay_end','replay:1',40),
              ('ss4_phrase','phrase:1',12),('ss5_wordsugg','wc:7',20),('ss6_wc_end','wc:7',60)]
        for n,s,w in jobs:
            await shot(p,n,s,w); print('done',n)
asyncio.run(main())
