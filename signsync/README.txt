SIGN SYNC - quick commands (Command Prompt, Windows, Python 3.11 64-bit)

First time only
  cd /d C:\signsync
  py -3.11 -m venv venv
  venv\Scripts\activate
  python -m pip install -r requirements.txt

Every new Command Prompt
  cd /d C:\signsync
  venv\Scripts\activate

Work
  python app.py         capture training pictures (saved in Image)
  python train.py       train the model
  python recognize.py   live recognition
  python app.py test    capture test pictures (saved in Test)
  python evaluate.py    accuracy table and confusion matrix

Web address for app.py and recognize.py: http://127.0.0.1:5000
Press Ctrl+C to stop. Run only one of the two at a time.
Do not change the versions in requirements.txt.
