import torch
import transformers
import torch.nn as nn
import pyvene as pv
import os
import gc
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration, AutoModelForCausalLM, BitsAndBytesConfig
from PIL import Image
NUM_LANGUAGE_LAYERS=32
language_embeddings=[[] for i in range(NUM_LANGUAGE_LAYERS)]
def load_model():
    quantization_config = BitsAndBytesConfig(load_in_4bit=True)
    model = LlavaForConditionalGeneration.from_pretrained("llava-hf/llava-1.5-7b-hf", dtype=torch.float16, device_map="cpu", quantization_config=quantization_config)
    model.to('cpu')
    processor=AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
    return model, processor
def reset_embedding_lists():
    global language_embeddings
    for i in range(len(language_embeddings)):
        language_embeddings[i]=[]
        language_embeddings[i].clear()
def make_hook(layer_idx):
    global language_embeddings
    def hook_language(base, source):
            print('appending embedding...')
            language_embeddings[layer_idx].append(base.squeeze(0).cpu())
            return base
    print(len(language_embeddings[0]))
    return hook_language
def get_pyvene_model(model, layers):
    conflist=[]
    for layer in layers:
        conflist.append({
        "layer": layer,
        "component": f'model.language_model.layers[{layer}].self_attn.o_proj.input',
        "intervention": make_hook(layer)
    })
    return pv.IntervenableModel(config=conflist, model=model).to('cpu')
def process_single(model, processor, prompt_text, image, layers):
        global language_embeddings
        with torch.no_grad():
            #name_embedding=torch.zeros((32,4096))
            name_embedding=[]
            inputs=processor(text=prompt_text, images=image, return_tensors='pt')
          #  inputs={'input_ids': torch.tensor(inputs['input_ids']).to('cpu'), 'attention_mask': torch.tensor(inputs['attention_mask']).to('cpu')}   
            print('running model...')
            print(len(language_embeddings[0]))
            a,b=model(base=inputs.to('cpu'))
            del a
            del b
            c=0
            print('getting embeddings...')
            print(len(language_embeddings[0]))
            print(language_embeddings[0])
            for layer in layers:
                name_embedding.append(language_embeddings[layer][-1][-1, :])
            c+=1
            reset_embedding_lists()
            del image
            del inputs
            gc.collect()
            torch.cpu.empty_cache()  
            return torch.stack(name_embedding)