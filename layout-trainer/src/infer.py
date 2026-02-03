import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from src.config import MODEL_NAME, OUTPUT_DIR

def main():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype, device_map="auto")
    model = PeftModel.from_pretrained(base, OUTPUT_DIR)
    model.eval()
    prompt = "RoomType=bedroom\nExistingFurniture:\n1. cat=sofa size=(2.100,0.900,0.850)\n2. cat=table size=(1.000,0.450,0.600)\nTask: Generate a new layout plan by assigning each item a position (x,z) in meters and a rotation (deg). Keep y=0 for floor placement.\nOutput JSON only with: items:[{cat,size,pos:[x,0,z],rot:[0,yaw,0]}]\n"
    inp = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.9, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    txt = tok.decode(out[0], skip_special_tokens=True)
    print(txt[len(prompt):].strip())

if __name__ == "__main__":
    main()
