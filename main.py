import argparse
from src.train import training
from src.predict import predict

parser = argparse.ArgumentParser()
parser.add_argument("command", choices=["train", "predict"])
parser.add_argument("--text", help="Nội dung thư cần kiểm tra")
args = parser.parse_args()

if args.command == "train":
    training()
else:
    print(predict(args.text))