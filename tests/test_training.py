import torch
from phase1.train import AssistantCollator, encode_training


class ToyTokenizer:
    def apply_chat_template(self,messages,tokenize=True,add_generation_prompt=False):
        # Test labels at a chat boundary independently of a model download.
        return [1,2,3] if add_generation_prompt else [1,2,3,40,41,9]


def test_mask_supervises_only_assistant_and_eos():
    rows=[{'id':'one','question':'Q','response':'A'}]
    encoded=encode_training(rows,ToyTokenizer(),'S',10)
    assert encoded[0]['labels']==[-100,-100,-100,40,41,9]
    batch=AssistantCollator(9)([encoded[0],{'input_ids':[1,4], 'attention_mask':[1,1],'labels':[-100,4]}])
    assert torch.equal(batch['labels'][1],torch.tensor([-100,4,-100,-100,-100,-100]))
    assert torch.equal(batch['attention_mask'][1],torch.tensor([1,1,0,0,0,0]))


def test_long_examples_fail_instead_of_truncating():
    import pytest
    with pytest.raises(ValueError,match='No silent truncation'):
        encode_training([{'id':'one','question':'Q','response':'A'}],ToyTokenizer(),'S',5)
