// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: MIT-0

import { render, screen, act, fireEvent } from "@testing-library/react";
import awsExports from "./aws-exports";

const mockFetchAuthSession = jest.fn();
const mockCredentials = jest.fn();
const mockFromCognitoIdentityPool = jest.fn();
const mockConfigure = jest.fn();
const mockSignOut = jest.fn();

jest.mock("@aws-amplify/ui-react/styles.css", () => ({}), { virtual: true });
jest.mock("aws-amplify", () => ({ Amplify: { configure: (...args) => mockConfigure(...args) } }));
jest.mock("aws-amplify/auth", () => ({ fetchAuthSession: () => mockFetchAuthSession() }));
jest.mock("@aws-amplify/ui-react", () => ({
  // Render the wrapped app as a signed-in user, like the Amplify Authenticator does after login.
  withAuthenticator: (Component, options) => {
    const Wrapped = (props) => <Component {...props} user={{ username: "admin" }} signOut={mockSignOut} />;
    Wrapped.authenticatorOptions = options;
    return Wrapped;
  },
}));
jest.mock("@aws-sdk/credential-providers", () => ({
  fromCognitoIdentityPool: (options) => mockFromCognitoIdentityPool(options),
}));
jest.mock("@aws-sdk/client-cognito-identity", () => ({
  CognitoIdentityClient: function (config) { return { config: { ...config, credentials: () => mockCredentials() } }; },
  GetIdCommand: function () {},
}));
jest.mock("@aws-sdk/client-s3", () => ({ S3Client: function (config) { return { kind: "s3", config }; } }));
jest.mock("@aws-sdk/client-bedrock-runtime", () => ({
  BedrockRuntimeClient: function (config) { return { kind: "bedrock", config }; },
}));
const mockVideoTable = jest.fn();
const mockVideoUpload = jest.fn();
jest.mock("./VideoTable/VideoTable", () => ({ VideoTable: (props) => mockVideoTable(props) }));
jest.mock("./VideoUpload/VideoUpload", () => ({ VideoUpload: (props) => mockVideoUpload(props) }));

const App = require("./App").default;
const configureCalls = [...mockConfigure.mock.calls];

const tokens = { idToken: { toString: () => "id-token" } };
const credentials = { accessKeyId: "AKIA", secretAccessKey: "secret", sessionToken: "token" };

// CRA's Jest config resets mock implementations before every test, so set them here.
beforeEach(() => {
  mockFromCognitoIdentityPool.mockImplementation((options) => ({ options }));
  mockVideoTable.mockImplementation(() => <div>video table</div>);
  mockVideoUpload.mockImplementation(() => <div>video upload</div>);
  mockFetchAuthSession.mockResolvedValue({ tokens });
  mockCredentials.mockResolvedValue(credentials);
});

test("configures Amplify with the user pool and hides self sign-up", () => {
  expect(configureCalls).toContainEqual([{
    Auth: { Cognito: { userPoolId: awsExports.aws_user_pools_id, userPoolClientId: awsExports.aws_user_pools_web_client_id } },
  }]);
  expect(App.authenticatorOptions).toEqual({ hideSignUp: true });
});

test("the Sign out button signs the user out", async () => {
  mockCredentials.mockResolvedValue(credentials);
  render(<App />);
  fireEvent.click(await screen.findByRole("button", { name: "Sign out" }));
  expect(mockSignOut).toHaveBeenCalledTimes(1);
});

test("shows Loading until credentials arrive, then renders upload and table with the clients", async () => {
  let resolveCredentials;
  mockCredentials.mockReturnValue(new Promise((resolve) => (resolveCredentials = resolve)));
  render(<App />);
  expect(screen.getByText("Loading...")).toBeInTheDocument();

  await act(async () => resolveCredentials(credentials));

  expect(await screen.findByText("Video Understanding Solution")).toBeInTheDocument();
  expect(screen.getByText("video upload")).toBeInTheDocument();
  expect(mockFromCognitoIdentityPool).toHaveBeenCalledWith({
    clientConfig: { region: awsExports.aws_cognito_region },
    identityPoolId: awsExports.aws_cognito_identity_pool_id,
    logins: { [`cognito-idp.${awsExports.aws_cognito_region}.amazonaws.com/${awsExports.aws_user_pools_id}`]: "id-token" },
  });

  const uploadProps = mockVideoUpload.mock.calls.at(-1)[0];
  expect(uploadProps).toMatchObject({ bucketName: awsExports.bucket_name, rawFolder: awsExports.raw_folder });
  expect(uploadProps.s3Client).toMatchObject({ kind: "s3", config: { region: awsExports.aws_cognito_region, credentials } });

  const tableProps = mockVideoTable.mock.calls.at(-1)[0];
  expect(tableProps.bedrockClient).toMatchObject({ kind: "bedrock", config: { credentials } });
  expect(tableProps).toMatchObject({
    fastModelId: awsExports.fast_model_id,
    balancedModelId: awsExports.balanced_model_id,
    restApiUrl: awsExports.rest_api_url,
    videosApiResource: awsExports.videos_api_resource,
    summaryFolder: awsExports.summary_folder,
    cognitoTs: tokens,
  });
});

test("refreshes credentials every 55 minutes and stops after unmount", async () => {
  jest.useFakeTimers();
  try {
    const view = render(<App />);
    await act(async () => {});
    expect(mockFetchAuthSession).toHaveBeenCalledTimes(1);

    await act(async () => jest.advanceTimersByTime(3300000));
    expect(mockFetchAuthSession).toHaveBeenCalledTimes(2);

    view.unmount();
    await act(async () => jest.advanceTimersByTime(3300000));
    expect(mockFetchAuthSession).toHaveBeenCalledTimes(2);
  } finally {
    jest.useRealTimers();
  }
});
