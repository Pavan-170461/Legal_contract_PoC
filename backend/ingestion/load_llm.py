import torch
import subprocess
import os
import transformers
from transformers import pipeline
from transformers import BitsAndBytesConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from langchain_community.llms import HuggingFacePipeline

# from app_config.logger_config import logger
from accelerate import Accelerator
accelerator = Accelerator()


def load_llm_model():
    ''' Load llama model from huggingface'''
    try:
        model = "meta-llama/Llama-2-7b-chat-hf"
        tokenizer = AutoTokenizer.from_pretrained(model)

        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
            do_sample=True,
            top_k=10,
            num_return_sequences=1,
            eos_token_id=tokenizer.eos_token_id,
        )

        return pipe
    except Exception as ex:
        logger.error("Error loading Llama model: %s", ex)
        raise ex

def save_model(model_path):
    ''' Save model to a local folder'''
    try:
        pipe= load_llm_model()
        pipe.save_pretrained(model_path)
    except Exception as ex:
        logger.error(ex)
        raise ex


def load_llama_model():
    ''' Load llama model from the local folder'''
    try:
        logger.debug("llama model loading")
        hf_token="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"
        subprocess.run(f'huggingface-cli login --token={hf_token}',shell=True)
        model_path= os.path.join(os.getcwd(),"models","llm_model","model")
        model_pipe = pipeline(task="text-generation", model = model_path,tokenizer= model_path,device_map="auto")
        model_pipe= accelerator.prepare(model_pipe)
        final_pipeline= HuggingFacePipeline(pipeline = model_pipe, model_kwargs = {'temperature':0})
        logger.debug("model loaded successfully")
        return final_pipeline
    except Exception as ex:
        logger.error(f"Error in load llama model. {ex.args}")
        raise ex

def load_eval_model():
    ''' Load llama3-8B model from model folder'''
    try: 
        hf_token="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"
        subprocess.run(f'huggingface-cli login --token={hf_token}',shell=True)
        model_path= os.path.join(os.getcwd(),"models","llm_model","evaluation_model")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            device_map="auto"
        )

        tokenizer = AutoTokenizer.from_pretrained(model_path, clean_up_tokenization_spaces=True)

        pipe = transformers.pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
            max_new_tokens=2500,
            do_sample=True,
            top_k=10,