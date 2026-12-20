FROM python:3.12-slim
RUN pip install --no-cache-dir matplotlib==3.10.3
COPY entry.py /entry.py
ENV HOME=/tmp MPLBACKEND=Agg
WORKDIR /tmp
USER 65534:65534
ENTRYPOINT ["python","-IB","/entry.py"]
