// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

import React, { Component, useState } from "react";
import { CreateMultipartUploadCommand,
  UploadPartCommand,
  CompleteMultipartUploadCommand,
  AbortMultipartUploadCommand,
  PutObjectCommand,
} from "@aws-sdk/client-s3";

import Form from "react-bootstrap/Form";
import InputGroup from 'react-bootstrap/InputGroup';
import Row from "react-bootstrap/Row";
import Col from "react-bootstrap/Col";
import Button from "react-bootstrap/Button";
import ProgressBar from 'react-bootstrap/ProgressBar';

import './VideoUpload.css';

export class VideoUpload extends Component {
  constructor(props) {
    super(props);
    this.state = {
      selectedVideoFiles: null,
      isUploading: false,
      currentUploadSize: 0,
      totalUploadSize: 0.001,
      uploadError: null,
    };

    this.s3Client = props.s3Client;
    this.bucketName = props.bucketName;
    this.rawFolder = props.rawFolder;
    this.maxParallelParts = 4; // at most 4 parts are read into memory at a time: about 40 MB, or 50 MB with the last part
  }

  cleanFileName = (rawFileName) => {
    return rawFileName.replace(/[^a-zA-Z0-9\-\.]/g, '_');
  }

  // Send bytes, not the browser File/Blob: the SDK's default request checksum cannot read a Blob body.
  toBytes = async (blob) => new Uint8Array(await blob.arrayBuffer())

  onFileChange = (event) => {
    this.setState({
      selectedVideoFiles: event.target.files,
    });
  };

  onFilesUpload = async () => {
    this.setState({
      isUploading: true,
      uploadError: null,
    });
    const failed = [];

    var totalSizeToUpload = 0.0
    for (let i = 0; i < this.state.selectedVideoFiles.length; i++) { 
      totalSizeToUpload += this.state.selectedVideoFiles[i].size
    }
    this.setState((state) => ({
      totalUploadSize: state.totalUploadSize + totalSizeToUpload
    }));
    
    for (let i = 0; i < this.state.selectedVideoFiles.length; i++) {
      const fileSize = this.state.selectedVideoFiles[i].size
      if(fileSize >=25e6){ // User Multipart upload
        let uploadId;
        try {
          const multipartUpload = await this.s3Client.send(
            new CreateMultipartUploadCommand({
              Bucket: this.bucketName,
              Key: `${this.rawFolder}/${this.cleanFileName(this.state.selectedVideoFiles[i].name)}`,
            }),
          );

          uploadId = multipartUpload.UploadId;

          // Multipart uploads require a minimum size of 5 MB per part.
          const partSize = 10e6
          const numberOfParts = Math.floor(fileSize / partSize)
          const lastPartSize = partSize + fileSize % partSize

          const uploadPart = async (j) => {
            const start = j * partSize;
            const end = (j === numberOfParts - 1 ) ? (start + lastPartSize) : (start + partSize)
            // Read each part only right before it is sent, so a large file is never held in memory at once.
            const body = await this.toBytes(this.state.selectedVideoFiles[i].slice(start, end))
            const singlePartUploadResult = await this.s3Client.send(
              new UploadPartCommand({
                Bucket: this.bucketName,
                Key: `${this.rawFolder}/${this.cleanFileName(this.state.selectedVideoFiles[i].name)}`,
                UploadId: uploadId,
                Body: body,
                PartNumber: j + 1,
              }),
            )
            this.setState((state) => ({
              currentUploadSize: state.currentUploadSize + ((j === numberOfParts - 1 ) ? lastPartSize : partSize)
            }));
            return singlePartUploadResult
          }

          // Upload the parts with a few parallel workers instead of all at once.
          const uploadResults = new Array(numberOfParts);
          let nextPart = 0;
          let partFailed = false;
          const worker = async () => {
            // After one part fails the upload is aborted, so the other workers stop taking parts.
            while (!partFailed && nextPart < numberOfParts) {
              const j = nextPart++;
              try {
                uploadResults[j] = await uploadPart(j);
              } catch (partError) {
                partFailed = true;
                throw partError;
              }
            }
          }
          // Wait for every worker to stop before aborting, so no part is sent to an aborted upload.
          const workers = await Promise.allSettled(Array.from({ length: Math.min(this.maxParallelParts, numberOfParts) }, worker));
          const failedWorker = workers.find(({ status }) => status === "rejected");
          if (failedWorker) throw failedWorker.reason;

          await this.s3Client.send(
            new CompleteMultipartUploadCommand({
              Bucket: this.bucketName,
              Key: `${this.rawFolder}/${this.cleanFileName(this.state.selectedVideoFiles[i].name)}`,
              UploadId: uploadId,
              MultipartUpload: {
                Parts: uploadResults.map(({ ETag }, i) => ({
                  ETag,
                  PartNumber: i + 1,
                })),
              },
            }),
          );
        } catch (err) {
          console.error(err);
          failed.push(this.state.selectedVideoFiles[i].name);

          if (uploadId) {
            const abortCommand = new AbortMultipartUploadCommand({
              Bucket: this.bucketName,
              Key: `${this.rawFolder}/${this.cleanFileName(this.state.selectedVideoFiles[i].name)}`,
              UploadId: uploadId,
            });

            try {
              await this.s3Client.send(abortCommand);
            } catch (abortError) {
              // Keep going: the error is shown and the other files still upload.
              console.error(abortError);
            }
          }
        }

      }else{ // Use simple upload
        // Upload file  
        try { 
          const command = new PutObjectCommand({
            Bucket: this.bucketName,
            Key: `${this.rawFolder}/${this.cleanFileName(this.state.selectedVideoFiles[i].name)}`,
            Body: await this.toBytes(this.state.selectedVideoFiles[i]),
          });
          await this.s3Client.send(command);
          this.setState((state) => ({
            currentUploadSize: state.currentUploadSize + parseInt(fileSize)
          }));
        } catch (error) {
          console.log(error)
          failed.push(this.state.selectedVideoFiles[i].name);
        }
      }
    }

    this.setState({
      isUploading: false,
      selectedVideoFiles: null,
      currentUploadSize: 0,
      totalUploadSize: 0.001,
      uploadError: failed.length ? `Upload failed for ${failed.join(", ")}. Please try again.` : null,
    });
  };

  render() {
    return (
      <>
        <Row>
          <Col xs={6}>
            <Form.Group controlId="formFile" className="mb-3 no-margin-bottom">
              <InputGroup>
                <InputGroup.Text id="video-upload-text">Upload video files</InputGroup.Text>
                <Form.Control
                  type="file"
                  accept="video/mp4,video/quicktime,.mp4,.MP4,.mov,.MOV"
                  onChange={this.onFileChange}
                  multiple={true}
                />
                <Button
                  onClick={this.onFilesUpload.bind(this)}
                  variant={!this.state.isUploading ? 'success' : 'primary'}
                  id="upload-video"
                  disabled={!this.state.selectedVideoFiles || this.state.isUploading}
                >
                  {this.state.isUploading ? 'Uploading . . .' : 'Upload'}
                </Button>
              </InputGroup>
            </Form.Group>
          </Col>
          <Col xs={6}>
            <p className="no-margin-bottom" align="left">Alternatively, upload to Amazon S3 bucket <i>"{this.bucketName}"</i> inside folder <i>"{this.rawFolder}"</i>.</p>
          </Col>
        </Row>
        { this.state.uploadError ? <Row><Col><div className="upload-error" role="alert">{this.state.uploadError}</div></Col></Row> : "" }
        { this.state.isUploading ? <Row><Col> <ProgressBar animated now={Math.floor(this.state.currentUploadSize / parseInt(this.state.totalUploadSize) * 100)} label={`${Math.floor(this.state.currentUploadSize / parseInt(this.state.totalUploadSize) * 100)}%`} /></Col></Row> : "" }
        { this.state.isUploading && Math.floor(this.state.currentUploadSize / parseInt(this.state.totalUploadSize) * 100) > 50 ? <Row><Col><p className="no-margin-bottom" align="left">When upload finishes, you can reload page or re-search the videos to refresh the video list.</p></Col></Row> : "" }
      </>
    );
  }
}
