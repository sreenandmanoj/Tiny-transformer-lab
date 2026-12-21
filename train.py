import argparse, torch
from model import TinyGPT

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    text = open("data.txt", encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {ch:i for i,ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    block_size, batch_size = 64, 32
    def batch(part):
        source = train_data if part == "train" else val_data
        ix = torch.randint(len(source)-block_size-1, (batch_size,))
        x = torch.stack([source[i:i+block_size] for i in ix])
        y = torch.stack([source[i+1:i+block_size+1] for i in ix])
        return x.to(device), y.to(device)
    model = TinyGPT(len(chars), block_size=block_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for step in range(args.steps):
        xb, yb = batch("train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        if step % 100 == 0 or step == args.steps-1:
            model.eval()
            with torch.no_grad():
                vx, vy = batch("val")
                _, val_loss = model(vx, vy)
            print(f"step={step:5d} train_loss={loss.item():.4f} val_loss={val_loss.item():.4f}")
            model.train()
    torch.save({"model": model.state_dict(), "chars": chars, "config": {"block_size":block_size}}, "tiny_gpt.pt")
    print(f"Saved tiny_gpt.pt on {device}")

if __name__ == "__main__":
    main()
