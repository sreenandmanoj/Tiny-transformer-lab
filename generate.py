import argparse, torch
from model import TinyGPT

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="")
    p.add_argument("--tokens", type=int, default=250)
    args = p.parse_args()
    ckpt = torch.load("tiny_gpt.pt", map_location="cpu", weights_only=False)
    chars = ckpt["chars"]; stoi = {c:i for i,c in enumerate(chars)}
    model = TinyGPT(len(chars), block_size=ckpt["config"]["block_size"])
    model.load_state_dict(ckpt["model"]); model.eval()
    prompt = args.prompt or chars[0]
    encoded = [stoi.get(c, 0) for c in prompt]
    out = model.generate(torch.tensor([encoded]), args.tokens)[0].tolist()
    print("".join(chars[i] for i in out))
if __name__ == "__main__":
    main()
