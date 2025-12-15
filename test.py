from reader import PaperReader

reader = PaperReader(api_key=".wHytf1mm8Ip6f0Ok",
                     store_endpoint= "",
store_ak = "",
store_sk = "",
store_bucket  = "",
store_provider = "",
store_prefix= "",
)

result = reader.read("tests/2512.02556v1.pdf")
print(result.content)
