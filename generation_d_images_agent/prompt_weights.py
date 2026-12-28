"""Weighted prompt parser adapted from Nova (MIT), without a neural model."""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Tuple
ROUND_BRACKET_MULTIPLIER=1.1
SQUARE_BRACKET_MULTIPLIER=1.0/1.1
_ATTENTION_RE=re.compile(r"""
    \\\( | \\\) | \\\[ | \\\] | \\\\ |
    \( | \[ |
    :\s*([+-]?[.\d]+)\s*\) |
    \) | \] |
    [^\\()\[\]:]+ |
    :
    """,re.VERBOSE)
@dataclass(frozen=True)
class Token:
    text: str
    weight: float
    def as_tuple(self)->Tuple[str,float]:
        return (self.text,self.weight)
def parse_attention(text:str)->List[List]:
    chunks:List[List]=[]
    round_stack:List[int]=[]
    square_stack:List[int]=[]
    def multiply(start:int,factor:float)->None:
        for index in range(start,len(chunks)): chunks[index][1]*=factor
    for match in _ATTENTION_RE.finditer(text):
        token,weight=match.group(0),match.group(1)
        if token.startswith("\\"): chunks.append([token[1:],1.0])
        elif token=="(": round_stack.append(len(chunks))
        elif token=="[": square_stack.append(len(chunks))
        elif weight is not None and round_stack: multiply(round_stack.pop(),float(weight))
        elif token==")" and round_stack: multiply(round_stack.pop(),ROUND_BRACKET_MULTIPLIER)
        elif token=="]" and square_stack: multiply(square_stack.pop(),SQUARE_BRACKET_MULTIPLIER)
        else: chunks.append([token,1.0])
    for position in round_stack: multiply(position,ROUND_BRACKET_MULTIPLIER)
    for position in square_stack: multiply(position,SQUARE_BRACKET_MULTIPLIER)
    if not chunks: return [["",1.0]]
    index=0
    while index+1<len(chunks):
        if abs(chunks[index][1]-chunks[index+1][1])<1e-9:
            chunks[index][0]+=chunks[index+1][0]
            chunks.pop(index+1)
        else: index+=1
    return chunks
def parse_prompt(text:str,precision:int=4)->List[Token]:
    result:List[Token]=[]
    for chunk,weight in parse_attention(text):
        for word in chunk.split(): result.append(Token(word,round(float(weight),precision)))
    return result
def flatten_tokens(tokens:List[Token])->List[Tuple[str,float]]:
    return [token.as_tuple() for token in tokens]
